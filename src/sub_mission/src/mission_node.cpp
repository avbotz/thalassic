#include "sub_mission/mission_node.hpp"

#include <chrono>
#include <exception>
#include <filesystem>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>

#include "nodes/nodes.hpp"
#include "sub_mission/mission_clock.hpp"
#include "sub_mission/resources.hpp"

using namespace std::chrono_literals;

namespace {

// Lets Groot2, which polls, fetch the tree's final state before the process exits.
constexpr auto GROOT_LINGER = 2s;
// For the ESCs after sub_control arms.
constexpr auto MOTOR_STARTUP = 4s;

// Logs each failure from the node that failed up to the root, and each SubTree as it starts.
class TraceLogger : public BT::StatusChangeLogger {
   public:
    TraceLogger(BT::TreeNode *root, rclcpp::Logger logger) : BT::StatusChangeLogger(root), logger(logger) {}

    void callback(BT::Duration, const BT::TreeNode &node, const BT::NodeStatus previous,
                  const BT::NodeStatus status) override {
        if (status == BT::NodeStatus::FAILURE) {
            RCLCPP_WARN(logger, "%s failed", path(node).c_str());
        } else if (status == BT::NodeStatus::RUNNING && previous == BT::NodeStatus::IDLE &&
                   node.type() == BT::NodeType::SUBTREE) {
            RCLCPP_INFO(logger, "Starting %s", path(node).c_str());
        }
    }

    void flush() override {}

   private:
    // Gate/in_front rather than Gate::1/in_front.
    static std::string path(const BT::TreeNode &node) {
        static const std::regex uid("::[0-9]+");
        return std::regex_replace(node.fullPath(), uid, "");
    }

    rclcpp::Logger logger;
};

}  // namespace

MissionNode::MissionNode() : rclcpp::Node("mission"), vehicle(*this) {
    mission = declare_parameter<std::string>("mission", "");
    role = declare_parameter<std::string>("role", "SURVEY");
    if (role != "SURVEY" && role != "SEARCH") {
        throw std::invalid_argument("sub_mission role must be SURVEY or SEARCH");
    }
    // Groot2Publisher binds the next port too.
    const auto port = declare_parameter<std::int64_t>("groot_port", 5555);
    if (port < 0 || port > 65534) {
        throw std::invalid_argument("sub_mission groot_port must be 0 (off) or a port up to 65534");
    }
    groot_port = static_cast<unsigned>(port);

    // Before anything times a wait.
    MissionClock::follow(get_clock(), get_parameter("use_sim_time").as_bool());

    // Deeper than the one latched state, so a kill and its release both arrive while a tick holds state_mutex.
    kill_sub = create_subscription<std_msgs::msg::Bool>("kill_switch", rclcpp::QoS(10).transient_local(),
                                                        [this](const std_msgs::msg::Bool &msg) { kill_callback(msg); });
    armed_sub = create_subscription<std_msgs::msg::Bool>("control/armed", rclcpp::QoS(1).transient_local(),
                                                         [this](const std_msgs::msg::Bool &msg) { armed = msg.data; });
    error_sub = create_subscription<Vehicle::ErrorMsg>("control/error", 10, [this](const Vehicle::ErrorMsg &msg) {
        const std::lock_guard<std::mutex> lock(state_mutex);
        vehicle.onError(msg);
    });
    odometry_sub = create_subscription<nav_msgs::msg::Odometry>("odometry/filtered", 10,
                                                                [this](const nav_msgs::msg::Odometry &msg) {
                                                                    const std::lock_guard<std::mutex> lock(state_mutex);
                                                                    vehicle.onOdometry(msg);
                                                                });
    props_sub = create_subscription<sub_vision_interfaces::msg::PropArray>(
        "vision/props", 10, [this](const sub_vision_interfaces::msg::PropArray &msg) { props_callback(msg); });
}

void MissionNode::kill_callback(const std_msgs::msg::Bool &msg) {
    const std::lock_guard<std::mutex> lock(state_mutex);
    if (msg.data == killed) {
        return;
    }
    if (msg.data) {
        ++kill_count;
        RCLCPP_WARN(get_logger(), "Kill switch engaged.");
    } else {
        vehicle.onRelease();
        RCLCPP_INFO(get_logger(), "Kill switch released.");
    }
    killed = msg.data;
}

void MissionNode::props_callback(const sub_vision_interfaces::msg::PropArray &msg) {
    const std::lock_guard<std::mutex> lock(state_mutex);
    // Each message is sub_vision's whole set, so a track it dropped goes too.
    props.clear();
    for (const auto &prop : msg.props) {
        props[prop.name] = prop;
    }
}

const MissionNode::Prop *MissionNode::prop(const std::string &name, const unsigned min_seen) const {
    const auto it = props.find(name);
    return it == props.end() || it->second.times_seen < min_seen ? nullptr : &it->second;
}

void MissionNode::registerNodes(BT::BehaviorTreeFactory &factory) {
    registerMotionNodes(factory, *this);
    registerPropNodes(factory, *this);
}

void MissionNode::initBlackboard(BT::Blackboard &blackboard) const { blackboard.set("role", role); }

void MissionNode::activate() {
    if (killed) {
        RCLCPP_INFO(get_logger(), "Waiting for the kill switch release...");
    }
    while (rclcpp::ok() && !interrupted && killed) {
        std::this_thread::sleep_for(100ms);
    }

    // sub_control drives the thrusters only once armed; it holds off while a sensor is missing (and logs which).
    auto next_log = std::chrono::steady_clock::now();
    while (rclcpp::ok() && !interrupted && !armed) {
        if (std::chrono::steady_clock::now() >= next_log) {
            RCLCPP_INFO(get_logger(), "Waiting for sub_control to arm (control/armed)...");
            next_log += 5s;
        }
        std::this_thread::sleep_for(100ms);
    }

    RCLCPP_INFO(get_logger(), "Waiting for the motors to start up");
    // In steps, so that an interrupt need not wait it out.
    const auto ready = MissionClock::now() + MOTOR_STARTUP;
    while (rclcpp::ok() && !interrupted && MissionClock::now() < ready) {
        std::this_thread::sleep_for(100ms);
    }
}

bool MissionNode::load_mission() {
    std::string available;
    for (const std::string &name : availableMissions()) {
        available += "\n  " + name;
    }
    if (mission.empty()) {
        RCLCPP_ERROR(get_logger(), "No mission selected. Relaunch with -p mission:=<name or path>. Available:%s",
                     available.c_str());
        return false;
    }
    const std::string path = resolveMissionPath(mission);
    if (!std::filesystem::exists(path)) {
        RCLCPP_ERROR(get_logger(), "Mission file '%s' does not exist. Available:%s", path.c_str(), available.c_str());
        return false;
    }

    try {
        BT::BehaviorTreeFactory factory;
        registerNodes(factory);
        for (const std::string &file : treeFiles()) {
            factory.registerBehaviorTreeFromFile(file);
        }
        // Registered again here, last, so an explicit path's trees win.
        auto blackboard = BT::Blackboard::create();
        initBlackboard(*blackboard);
        tree = factory.createTreeFromFile(path, blackboard);
        RCLCPP_INFO(get_logger(), "Loaded mission from %s (role %s)", path.c_str(), role.c_str());
    } catch (const std::exception &error) {
        RCLCPP_ERROR(get_logger(), "Failed to load mission '%s': %s", path.c_str(), error.what());
        return false;
    }

    status_logger = std::make_unique<TraceLogger>(tree->rootNode(), get_logger());
    // Up before the run so Groot2 can connect. Optional: a port taken by another process must not cost the run.
    if (groot_port != 0) {
        try {
            groot_publisher = std::make_unique<BT::Groot2Publisher>(*tree, groot_port);
            RCLCPP_INFO(get_logger(), "Groot2 live view on port %u.", groot_port);
        } catch (const std::exception &error) {
            RCLCPP_WARN(get_logger(), "Groot2 live view unavailable on port %u (%s); running without it.", groot_port,
                        error.what());
        }
    }
    return true;
}

void MissionNode::execute() {
    if (!tree) {
        RCLCPP_ERROR(get_logger(), "No mission tree loaded.");
        return;
    }
    RCLCPP_INFO(get_logger(), "Executing mission '%s'", mission.c_str());

    {
        std::unique_lock<std::mutex> state(state_mutex);
        const std::uint64_t kills = kill_count;
        BT::NodeStatus status = BT::NodeStatus::IDLE;
        try {
            while (rclcpp::ok() && !interrupted) {
                if (killed || kill_count != kills) {
                    // sub_control drops commands while killed and re-zeroes the pose at the release, so nothing in the
                    // tree still applies. `restart` runs it again.
                    tree->haltTree();
                    RCLCPP_WARN(get_logger(), "Kill switch engaged: mission '%s' stopped.", mission.c_str());
                    return;
                }
                status = tree->tickOnce();
                if (status != BT::NodeStatus::RUNNING) {
                    break;
                }
                state.unlock();
                tree->sleep(50ms);
                state.lock();
            }
            if (status == BT::NodeStatus::RUNNING || status == BT::NodeStatus::IDLE) {
                // interrupt() (SIGINT or SIGTERM, e.g. `restart` stopping us) or an rclcpp shutdown.
                tree->haltTree();
                RCLCPP_WARN(get_logger(), "Mission '%s' interrupted.", mission.c_str());
            } else {
                RCLCPP_INFO(get_logger(), "Mission '%s' finished with %s.", mission.c_str(), BT::toStr(status).c_str());
            }
        } catch (const std::exception &error) {
            RCLCPP_ERROR(get_logger(), "Mission '%s' threw: %s", mission.c_str(), error.what());
            tree->haltTree();
        }
        if (!rclcpp::ok()) {
            return;  // nothing left to publish on
        }
        // Don't leave a velocity running. Hold submerged: a breach outside the octagon ends a run.
        vehicle.stop();
    }
    // The process exits next, which could drop the stop before sub_control has it.
    vehicle.flush();
}

bool MissionNode::run() {
    // Load first so XML mistakes surface at launch, before the sub is unkilled.
    if (!load_mission()) {
        return false;
    }
    activate();
    if (interrupted || !rclcpp::ok()) {
        RCLCPP_INFO(get_logger(), "Interrupted before mission '%s' started.", mission.c_str());
        return true;
    }
    execute();

    if (groot_publisher) {
        const auto deadline = std::chrono::steady_clock::now() + GROOT_LINGER;
        while (!interrupted && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(100ms);
        }
    }
    return true;
}
