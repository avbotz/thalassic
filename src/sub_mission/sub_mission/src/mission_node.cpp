#include "sub_mission/mission_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <filesystem>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "nodes/nodes.hpp"
#include "sub_mission/resources.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

using namespace std::chrono_literals;

namespace {

constexpr auto TICK = 50ms;
// Lets Groot2, which polls, fetch the tree's final state before the process exits.
constexpr auto GROOT_LINGER = 2s;
// sub_vision publishes at 2 Hz even without a camera.
constexpr auto PROPS_FRESH = 2s;
// For sub_vision to hear of a rebased pose and put its props in the new frame.
constexpr auto REBASE_SETTLE = 1s;
// How long a resumed mission waits for the props the last process knew.
constexpr auto RESUME_PROPS = 2s;
// A sub_control that crashed takes commands again after some 3 s.
constexpr auto LET_GO_WAIT = 10s;
// Points: the way it has come is written down with every checkpoint.
constexpr std::size_t MOST_OF_THE_WAY = 400;

double seconds(const MissionClock::duration duration) { return std::chrono::duration<double>(duration).count(); }

// Logs what fails, from the node that failed up to the root, and each SubTree as it starts.
class TraceLogger : public BT::StatusChangeLogger {
   public:
    TraceLogger(BT::TreeNode *root, rclcpp::Logger logger) : BT::StatusChangeLogger(root), logger(logger) {}

    void callback(BT::Duration, const BT::TreeNode &node, const BT::NodeStatus previous,
                  const BT::NodeStatus status) override {
        // A reactive parent asks its conditions at every tick: those answers are no news.
        const bool news = node.type() == BT::NodeType::ACTION || previous == BT::NodeStatus::RUNNING;
        if (status == BT::NodeStatus::FAILURE && news) {
            if (!again(failed, node)) {
                RCLCPP_WARN(logger, "%s failed", path(node).c_str());
            }
        } else if (status == BT::NodeStatus::RUNNING && previous == BT::NodeStatus::IDLE &&
                   node.type() == BT::NodeType::SUBTREE) {
            if (!again(started, node)) {
                RCLCPP_INFO(logger, "Starting %s", path(node).c_str());
            }
        }
    }

    void flush() override {}

   private:
    using Times = std::map<std::uint16_t, MissionClock::time_point>;

    // Whether it did so a few ticks ago too: under a reactive parent a sequence fails at every tick.
    static bool again(Times &last, const BT::TreeNode &node) {
        const auto now = MissionClock::now();
        const auto [entry, first] = last.try_emplace(node.UID(), now);
        return !first && now - std::exchange(entry->second, now) < 5 * TICK;
    }

    // Gate/in_front rather than Gate::1/in_front.
    static std::string path(const BT::TreeNode &node) {
        static const std::regex uid("::[0-9]+");
        return std::regex_replace(node.fullPath(), uid, "");
    }

    rclcpp::Logger logger;
    Times failed;
    Times started;
};

const char *toStr(const std::uint8_t task_state) {
    using sub_mission_interfaces::msg::TaskStatus;
    switch (task_state) {
        case TaskStatus::SUCCEEDED:
            return "succeeded";
        case TaskStatus::FAILED:
            return "failed";
        case TaskStatus::TIMED_OUT:
            return "timed out";
        case TaskStatus::SKIPPED:
            return "skipped";
        default:
            return "not finished";
    }
}

}  // namespace

MissionNode::MissionNode() : rclcpp::Node("mission"), vehicle(*this) {
    parameters.declare(*this);
    parameters.validate();
    vehicle.ceiling = parameters.ceiling;
    vehicle.floor = parameters.floor;
    check = declare_parameter<bool>("check", false);
    checkpoint = declare_parameter<std::string>("checkpoint", "");
    if (declare_parameter<bool>("resume", false) && !restore()) {
        RCLCPP_WARN(get_logger(), "No run to carry on with in '%s': starting one.", checkpoint.c_str());
    }

    // Before anything times a wait.
    MissionClock::follow(get_clock(), get_parameter("use_sim_time").as_bool());

    // Deeper than the one latched state, so a kill and its release both arrive while a tick holds state_mutex.
    const auto latched = rclcpp::QoS(10).transient_local();
    subscriptions.push_back(create_subscription<std_msgs::msg::Bool>(
        "kill_switch", latched, [this](const std_msgs::msg::Bool &msg) { kill_callback(msg); }));
    subscriptions.push_back(create_subscription<Vehicle::SetpointMsg>(
        "motion_setpoint", 10, [this](const Vehicle::SetpointMsg &msg, const rclcpp::MessageInfo &info) {
            if (!vehicle.sent(info)) {
                setpoint_callback(msg);
            }
        }));
    subscriptions.push_back(create_subscription<PoseReset>("control/pose_reset", latched,
                                                           [this](const PoseReset &msg) { reset_callback(msg); }));
    subscriptions.push_back(create_subscription<ControllerStatus>(
        "control/status", 1, [this](const ControllerStatus &msg) { status_callback(msg); }));
    subscriptions.push_back(
        create_subscription<Vehicle::ErrorMsg>("control/error", 10, [this](const Vehicle::ErrorMsg &msg) {
            const std::lock_guard<std::mutex> lock(state_mutex);
            vehicle.onError(msg);
        }));
    subscriptions.push_back(create_subscription<nav_msgs::msg::Odometry>(
        "odometry/filtered", 10, [this](const nav_msgs::msg::Odometry &msg) {
            const std::lock_guard<std::mutex> lock(state_mutex);
            vehicle.onOdometry(msg);
        }));
    for (const auto &[topic, props] : {std::pair{"vision/props", &vision}, {"acoustics/props", &acoustics}}) {
        subscriptions.push_back(create_subscription<PropArray>(
            topic, 10, [this, props = props](const PropArray &msg, const rclcpp::MessageInfo &info) {
                PropSet::Publisher publisher;
                std::ranges::copy(info.get_rmw_message_info().publisher_gid.data, publisher.begin());
                props_callback(*props, msg, publisher);
            }));
    }
    tf_listener = std::make_unique<tf2_ros::TransformListener>(
        tf_buffer, this, false, tf2_ros::DynamicListenerQoS(), tf2_ros::StaticListenerQoS(),
        tf2_ros::detail::get_default_transform_listener_sub_options(),
        tf2_ros::detail::get_default_transform_listener_static_sub_options(), true);

    launch_torpedo = create_client<LaunchTorpedo>("launch_torpedo");
    set_dropper = create_client<SetDropper>("set_dropper");
    set_grabber = create_client<SetGrabber>("set_grabber");

    focus_publisher =
        create_publisher<sub_vision_interfaces::msg::Focus>("vision/focus", rclcpp::QoS(1).transient_local());
    status_publisher = create_publisher<StatusMsg>("mission/status", rclcpp::QoS(1).transient_local());
    status_timer = create_wall_timer(1s, [this] {
        const std::lock_guard<std::mutex> lock(state_mutex);
        report();
    });
}

void MissionNode::kill_callback(const std_msgs::msg::Bool &msg) {
    const std::lock_guard<std::mutex> lock(state_mutex);
    if (msg.data == killed) {
        return;
    }
    killed = msg.data;
    if (killed) {
        RCLCPP_WARN(get_logger(), "Kill switch engaged.");
        // The next release begins another run, and no propeller of that one may start by this one's commands.
        vehicle.silent = vehicle.silent || state != StatusMsg::WAITING;
    } else {
        RCLCPP_INFO(get_logger(), "Kill switch released.");
    }
}

void MissionNode::setpoint_callback(const Vehicle::SetpointMsg &msg) {
    const bool lets_go =
        std::ranges::all_of(msg.mode, [](auto mode) { return mode == Vehicle::SetpointMsg::EFFORT; }) &&
        std::ranges::all_of(msg.effort, [](double effort) { return effort == 0.0; });
    const std::lock_guard<std::mutex> lock(state_mutex);
    let_go = let_go || (lets_go && state == StatusMsg::RUNNING);
}

void MissionNode::status_callback(const ControllerStatus &msg) {
    const std::lock_guard<std::mutex> lock(state_mutex);
    armed = msg.armed;
    failsafe = msg.failsafe;
    resets = msg.pose_resets;
    // Whoever sends a single command to let go does not wait until the mission hears it as well; and it may be one that
    // hangs, or is just being replaced. Taken for a command that got lost, that would start the propellers again.
    const bool ours = vehicle.last_sent.id != 0 && msg.command_id == vehicle.last_sent.id;
    if (!armed || reset_to_come()) {
        followed = false;
    } else if (state == StatusMsg::RUNNING && ours && !msg.let_go && !std::exchange(followed, true)) {
        save_progress();
    }
    const bool going_on = state == StatusMsg::RUNNING || (resume && state == StatusMsg::WAITING);
    let_go = let_go || (going_on && followed && msg.let_go && !vehicle.limp);
}

void MissionNode::reset_callback(const PoseReset &msg) {
    const std::lock_guard<std::mutex> lock(state_mutex);
    const bool first = !zeroed;
    zeroed = rclcpp::Time(msg.header.stamp, RCL_ROS_TIME);
    if (resume && state == StatusMsg::WAITING) {
        if (first && (msg.new_run ? zeroed->nanoseconds() == progress.run : msg.count == progress.resets)) {
            return;  // the run to carry on with already knows this one
        }
        if (msg.new_run) {
            RCLCPP_WARN(get_logger(), "The checkpoint is from an earlier run: starting a new one.");
            resume = false;
            progress = {};
            way.clear();
            way_step = WAY_STEP;
            bumps.clear();
        }
    }
    progress.resets = msg.count;
    if (msg.new_run || (first && !resume)) {
        // Nothing in odom from before still holds: no target, prop or place.
        vehicle.silent = vehicle.silent || state != StatusMsg::WAITING;
        vehicle.onNewRun();
        vision.clear();
        acoustics.clear();
        return;
    }
    RCLCPP_WARN(get_logger(),
                "The pose was re-zeroed during the run, at (%.2f, %.2f), %.2f rad: carrying on from there.", msg.x,
                msg.y, msg.yaw);
    vehicle.onRebase(msg.x, msg.y, msg.yaw);
    rebased = MissionClock::unpaused();
    save_progress();
}

void MissionNode::props_callback(PropSet &props, const PropArray &msg, const PropSet::Publisher &publisher) {
    const std::lock_guard<std::mutex> lock(state_mutex);
    if (rebased != MissionClock::time_point::min() && MissionClock::unpaused() - rebased < REBASE_SETTLE) {
        return;
    }
    std::vector<Prop> in_run = msg.props;
    std::erase_if(in_run, [](const Prop &prop) {
        const Pose pose = origin(prop);
        return !std::isfinite(pose[X] + pose[Y] + pose[Z] + pose[YAW]);
    });
    const tf2::Transform turn(tf2::Quaternion(tf2::Vector3(0.0, 0.0, 1.0), vehicle.origin[YAW]));
    for (Prop &prop : in_run) {
        const Pose pose = vehicle.inRun(origin(prop));
        prop.pose.covariance = tf2::transformCovariance(prop.pose.covariance, turn);
        prop.pose.pose.position.x = pose[X];
        prop.pose.pose.position.y = pose[Y];
        prop.pose.pose.orientation.z = std::sin(pose[YAW] / 2.0);
        prop.pose.pose.orientation.w = std::cos(pose[YAW] / 2.0);
    }
    props.update(in_run, publisher);
}

const Prop *MissionNode::prop(const std::string &name, const unsigned min_seen) const {
    const Prop *seen = vision.find(name, min_seen);
    return seen != nullptr ? seen : acoustics.find(name, min_seen);
}

std::string MissionNode::leftRole() const {
    const Prop *gate = prop("gate");
    if (const std::string read = gate != nullptr ? leftPanel(*gate) : ""; !read.empty()) {
        return read;
    }
    return !parameters.left_role.empty() ? parameters.left_role : gate != nullptr ? label(*gate, "left_role") : "";
}

std::vector<std::string> MissionNode::prop_names() const {
    std::vector<std::string> names = vision.names();
    std::ranges::copy(acoustics.names(), std::back_inserter(names));
    return names;
}

std::vector<Obstacle> MissionNode::obstacles(const double room, const double doubt) const {
    // The hull reaches 0.21 m below base_link.
    constexpr double BENEATH = 0.3;  // m
    const double lowest = std::min(vehicle.measured()[Z], vehicle.target(Z));
    std::vector<Obstacle> found;
    const std::vector<std::string> names = prop_names();
    for (const Solid &solid : parameters.solids()) {
        for (const std::string &name : names) {
            const Prop *known = matches(solid.prop, name) ? prop(name) : nullptr;
            if (known != nullptr && origin(*known)[Z] + solid.top + BENEATH > lowest) {
                const Pose at = outOf(origin(*known), {0.0, solid.left, 0.0, 0.0, 0.0, 0.0});
                found.push_back({{at[X], at[Y]}, solid.radius, solid.radius + room + std::min(sigma(*known), doubt)});
            }
        }
    }
    for (const Point &bump : bumps) {
        found.push_back({bump, 0.0, room});
    }
    return found;
}

const tf2::Transform *MissionNode::tool(const std::string &name) {
    const auto known = tools.find(name);
    if (known != tools.end()) {
        return &known->second;
    }
    // Frames share the robot's prefix, marlin_v3/.
    const std::string &base = vehicle.base_frame;
    try {
        const auto found =
            tf_buffer.lookupTransform(base, base.substr(0, base.rfind('/') + 1) + name, tf2::TimePointZero).transform;
        const tf2::Transform transform(
            tf2::Quaternion(found.rotation.x, found.rotation.y, found.rotation.z, found.rotation.w),
            tf2::Vector3(found.translation.x, found.translation.y, found.translation.z));
        return &tools.emplace(name, transform).first->second;
    } catch (const tf2::TransformException &error) {
        RCLCPP_ERROR(get_logger(), "No %s on the vehicle: %s", name.c_str(), error.what());
        return nullptr;
    }
}

double MissionNode::elapsed() const {
    return state == StatusMsg::WAITING ? 0.0 : seconds(MissionClock::unpaused() - began);
}

TaskRecord &MissionNode::task(const std::string &name) {
    auto &tasks = progress.tasks;
    const auto known = std::ranges::find(tasks, name, &TaskRecord::name);
    return known != tasks.end() ? *known : tasks.emplace_back(TaskRecord{.name = name});
}

void MissionNode::focus(const std::vector<std::string> &props) {
    focused = props;
    sub_vision_interfaces::msg::Focus msg;
    msg.props = props;
    focus_publisher->publish(msg);
}

void MissionNode::report() {
    publish_status();
    save_progress();
}

void MissionNode::use(const std::string &payload) {
    progress.spent.insert(payload);
    refresh_blackboard();
    report();
}

void MissionNode::expect(const std::string &payload, std::function<std::optional<bool>()> gone) {
    expected.emplace_back(payload, std::move(gone));
}

void MissionNode::collect() {
    std::erase_if(expected, [this](const auto &asked) {
        const std::optional<bool> gone = asked.second();
        if (gone.value_or(false)) {
            use(asked.first);
        }
        return gone.has_value();
    });
}

void MissionNode::refresh_blackboard() {
    if (!tree) {
        return;
    }
    const auto next = [this](const std::string &payload, const char *device) {
        const auto spent = progress.spent.count(payload + "_0") + progress.spent.count(payload + "_1");
        return parameters.fitted(device) ? static_cast<int>(spent) : 2;
    };
    const auto blackboard = tree->rootBlackboard();
    blackboard->set("time_left", time_left());
    blackboard->set("torpedo", next("torpedo", "torpedoes"));
    blackboard->set("marker", next("marker", "droppers"));
    blackboard->set("left_role", leftRole());
    const Prop *gate = prop("gate");
    blackboard->set("panel_read", gate != nullptr && !leftPanel(*gate).empty() ? 1 : 0);
}

void MissionNode::save_progress() {
    // Until begin() the file is another process's, maybe with the run to carry on with.
    if (checkpoint.empty() || state == StatusMsg::WAITING || !tree) {
        return;
    }
    // Whom it is let go by, if not by the mission itself, is somebody else.
    progress.followed = followed && !vehicle.limp;
    progress.odom = {vehicle.origin[X], vehicle.origin[Y], vehicle.origin[YAW]};
    progress.bumps = bumps;
    progress.way = way;
    const auto blackboard = tree->rootBlackboard();
    progress.blackboard.clear();
    for (const auto &key : blackboard->getKeys()) {
        const auto entry = blackboard->getAnyLocked(std::string(key));
        if (entry->isNumber()) {
            progress.blackboard[std::string(key)] = entry->cast<double>();
        } else if (entry->isString()) {
            progress.blackboard[std::string(key)] = entry->cast<std::string>();
        }
    }
    try {
        progress.save(checkpoint);
    } catch (const std::exception &error) {
        RCLCPP_WARN(get_logger(), "No checkpoint: %s", error.what());
    }
}

std::vector<std::string> MissionNode::warnings() const {
    std::vector<std::string> warnings;
    if (!paused.empty()) {
        warnings.push_back((state == StatusMsg::WAITING ? "waiting for " : "paused, waiting for ") + paused);
    }
    if (state == StatusMsg::RUNNING) {
        if (!vision.heard) {
            warnings.emplace_back("no vision/props yet");
        } else if (const auto age = MissionClock::unpaused() - *vision.heard; age > PROPS_FRESH) {
            warnings.push_back("vision/props silent for " + std::to_string(std::lround(seconds(age))) + " s");
        }
        if (vehicle.error && !vehicle.error->xy_measured) {
            warnings.emplace_back("x and y are not measured (no DVL)");
        }
    }
    return warnings;
}

void MissionNode::publish_status() {
    StatusMsg msg;
    msg.header.stamp = now();
    msg.state = state;
    msg.mission = parameters.mission;
    msg.role = tree ? tree->rootBlackboard()->get<std::string>("role") : parameters.role;
    msg.start_heading = static_cast<float>(parameters.start_heading);
    msg.elapsed = static_cast<float>(elapsed());
    msg.time_left = static_cast<float>(time_left());
    for (const TaskRecord &record : progress.tasks) {
        TaskMsg task;
        task.name = record.name;
        task.state = record.state;
        task.duration = static_cast<float>(record.duration);
        msg.tasks.push_back(task);
        if (record.state == TaskMsg::RUNNING) {
            msg.task = record.name;  // the innermost, which began last
        }
    }
    msg.warnings = warnings();
    status_publisher->publish(msg);
}

void MissionNode::registerNodes(BT::BehaviorTreeFactory &factory) {
    registerMotionNodes(factory, *this);
    registerPropNodes(factory, *this);
    registerActuatorNodes(factory, *this);
    registerTaskNodes(factory, *this);
}

void MissionNode::initBlackboard(BT::Blackboard &blackboard) const {
    for (const auto &[name, value] : parameters.measures()) {
        blackboard.set(name, value);
    }
    blackboard.set("role", parameters.role);
    blackboard.set("left_role", parameters.left_role);
    blackboard.set("panel_read", 0);
    blackboard.set("side", 1.0);
    blackboard.set("passed_unseen", 0.0);
    blackboard.set("grabber", parameters.fitted("grabber") ? 1 : 0);
    blackboard.set("objects", 0.0);
    blackboard.set("surfaced", 0);
    blackboard.set("start_heading", parameters.start_heading);
    blackboard.set("home_x", 0.0);
    blackboard.set("home_y", 0.0);
    blackboard.set("home_yaw", std::isfinite(parameters.start_heading) ? parameters.start_heading : 0.0);
    blackboard.set("torpedo", 0);
    blackboard.set("marker", 0);
    blackboard.set("filled", std::string());
    blackboard.set("time_left", parameters.run_time);
}

bool MissionNode::load_mission() {
    std::string available;
    for (const std::string &name : availableMissions()) {
        available += "\n  " + name;
    }
    if (parameters.mission.empty()) {
        RCLCPP_ERROR(get_logger(), "No mission selected. Relaunch with -p mission:=<name or path>. Available:%s",
                     available.c_str());
        return false;
    }
    const std::string path = resolveMissionPath(parameters.mission);
    if (!std::filesystem::exists(path)) {
        RCLCPP_ERROR(get_logger(), "Mission file '%s' does not exist. Available:%s", path.c_str(), available.c_str());
        return false;
    }

    try {
        BT::BehaviorTreeFactory factory;
        registerNodes(factory);
        // Every tree and mission, so that one can run any other as a SubTree, and the defaults of their ports.
        factory.registerBehaviorTreeFromFile(projectFile());
        // The mission's again, last, so an explicit path's trees win.
        auto blackboard = BT::Blackboard::create();
        initBlackboard(*blackboard);
        const std::lock_guard<std::mutex> lock(state_mutex);
        tree = factory.createTreeFromFile(path, blackboard);
        RCLCPP_INFO(get_logger(), "Loaded mission from %s (role %s)", path.c_str(), parameters.role.c_str());
    } catch (const std::exception &error) {
        RCLCPP_ERROR(get_logger(), "Failed to load mission '%s': %s", path.c_str(), error.what());
        return false;
    }

    status_logger = std::make_unique<TraceLogger>(tree->rootNode(), get_logger());
    // Up before the run so Groot2 can connect. Optional: a port taken by another process must not cost the run.
    const auto port = static_cast<unsigned>(parameters.groot_port);
    if (port != 0) {
        try {
            groot_publisher = std::make_unique<BT::Groot2Publisher>(*tree, port);
            RCLCPP_INFO(get_logger(), "Groot2 live view on port %u.", port);
        } catch (const std::exception &error) {
            RCLCPP_WARN(get_logger(), "Groot2 live view unavailable on port %u (%s); running without it.", port,
                        error.what());
        }
    }
    return true;
}

bool MissionNode::restore() {
    const auto saved = Checkpoint::load(checkpoint);
    if (!saved) {
        return false;
    }
    progress = *saved;
    vehicle.origin = {progress.odom[0], progress.odom[1], 0.0, 0.0, 0.0, progress.odom[2]};
    bumps = progress.bumps;
    way = progress.way;
    followed = progress.followed;
    resume = true;
    return true;
}

std::string MissionNode::missing() const {
    if (killed) {
        return std::string(RELEASE);
    }
    if (!armed) {
        return "sub_control to arm (control/status)";
    }
    if (reset_to_come()) {
        return "the last pose reset (control/pose_reset)";
    }
    if (failsafe) {
        return "sub_control's failsafe to end (no state estimate or IMU)";
    }
    return vehicle.controlled() ? "" : "sub_control (control/error)";
}

bool MissionNode::activate() {
    const auto asked = std::chrono::steady_clock::now();
    auto next_log = asked;
    std::optional<MissionClock::time_point> ready;  // since when nothing is missing
    while (rclcpp::ok() && !interrupted) {
        std::string waiting;
        std::chrono::duration<double> delay{};
        {
            const std::lock_guard<std::mutex> lock(state_mutex);
            // A pose reset may make this a new run at any time.
            delay = std::chrono::duration<double>(resume ? 0.0 : parameters.start_delay);
            waiting = missing();
            if (waiting.empty() && now().nanoseconds() == 0) {
                waiting = "the simulator's time (/clock)";
            } else if (waiting.empty() && !zeroed) {
                waiting = "sub_control to zero the pose (control/pose_reset)";
            } else if (waiting.empty() && !vehicle.connected()) {
                waiting = "sub_control to listen (motion_setpoint)";
            } else if (waiting.empty() && vehicle.odometry_stamp < *zeroed) {
                waiting = "the zeroed pose (odometry/filtered)";
            } else if (waiting.empty() && resume && !vision.heard &&
                       std::chrono::steady_clock::now() - asked < RESUME_PROPS) {
                waiting = "sub_vision (vision/props)";
            }
            paused = waiting;
        }
        if (waiting.empty()) {
            ready = ready.value_or(MissionClock::now());
            if (MissionClock::now() - *ready >= delay) {
                return true;
            }
        } else {
            ready.reset();
            if (std::chrono::steady_clock::now() >= next_log) {
                RCLCPP_INFO(get_logger(), "Waiting for %s...", waiting.c_str());
                next_log += 5s;
            }
        }
        std::this_thread::sleep_for(20ms);
    }
    return false;
}

void MissionNode::begin() {
    const std::lock_guard<std::mutex> lock(state_mutex);
    if (resume) {
        // Whatever was running did not finish. The innermost, met last, may be what brought the process down.
        const auto running = [](const TaskRecord &record) { return record.state == TaskMsg::RUNNING; };
        const auto culprit = std::find_if(progress.tasks.rbegin(), progress.tasks.rend(), running);
        if (culprit != progress.tasks.rend()) {
            ++culprit->crashes;
        }
        for (TaskRecord &record : progress.tasks) {
            record.state = running(record) ? TaskMsg::PENDING : record.state;
        }
        for (const auto &[key, value] : progress.blackboard) {
            try {
                std::visit([&](const auto &held) { tree->rootBlackboard()->set(key, held); }, value);
            } catch (const std::exception &error) {
                RCLCPP_WARN(get_logger(), "Not restored: %s", error.what());
            }
        }
    } else {
        const auto known = progress.resets;
        progress = {};
        progress.run = zeroed ? zeroed->nanoseconds() : 0;
        progress.arguments = parameters.arguments();
        // The officials' clock runs while the diver lets go.
        progress.started = (now() - rclcpp::Duration::from_seconds(parameters.start_delay)).nanoseconds();
        progress.resets = known;
    }
    began = MissionClock::unpaused() - MissionClock::duration(now().nanoseconds() - progress.started);
    state = StatusMsg::RUNNING;
    RCLCPP_INFO(get_logger(), "%s mission '%s' with %.0f s left.", resume ? "Carrying on with" : "Executing",
                parameters.mission.c_str(), time_left());
    refresh_blackboard();
    report();
}

bool MissionNode::step() {
    const std::lock_guard<std::mutex> lock(state_mutex);
    if (vehicle.silent) {
        return false;
    }
    if (let_go) {
        RCLCPP_WARN(get_logger(), "Somebody let go of the vehicle: the run is over.");
        state = StatusMsg::STOPPED;
        return false;
    }
    if (const std::string waiting = missing(); !waiting.empty()) {
        if (paused != waiting) {
            RCLCPP_WARN(get_logger(), "Paused: waiting for %s.", waiting.c_str());
            paused = waiting;
            MissionClock::pause();
        }
        return true;
    }
    if (!paused.empty()) {
        RCLCPP_INFO(get_logger(), "Carrying on.");
        paused.clear();
        MissionClock::resume();
        // sub_control may have let go of them, or be another process than the one that had them.
        vehicle.resend();
    }

    if (vehicle.unanswered()) {
        RCLCPP_WARN(get_logger(), "sub_control has not taken up the last command: sending the targets again.");
        vehicle.resend();
    }

    collect();
    refresh_blackboard();
    const auto note = [this](const Point &at) {
        if (way.empty() || distance(way.back(), at) > way_step) {
            way.push_back(at);
        }
    };
    note({vehicle.measured()[X], vehicle.measured()[Y]});
    if (way.size() > MOST_OF_THE_WAY) {
        way_step *= 2.0;
        std::ranges::for_each(std::exchange(way, {}), note);
    }
    try {
        // Exactly once: tickOnce() would let a node that asks to be woken, as each retry does, keep the lock.
        const BT::NodeStatus status = tree->tickExactlyOnce();
        if (status == BT::NodeStatus::RUNNING) {
            return true;
        }
        state = status == BT::NodeStatus::FAILURE ? StatusMsg::FAILED : StatusMsg::SUCCEEDED;
        RCLCPP_INFO(get_logger(), "Mission '%s' finished with %s.", parameters.mission.c_str(),
                    BT::toStr(status).c_str());
    } catch (const std::exception &error) {
        RCLCPP_ERROR(get_logger(), "Mission '%s' threw: %s", parameters.mission.c_str(), error.what());
        state = StatusMsg::FAILED;
    }
    return false;
}

void MissionNode::finish() {
    {
        const std::lock_guard<std::mutex> lock(state_mutex);
        vehicle.silent = vehicle.silent || killed || reset_to_come();
        if (state == StatusMsg::RUNNING) {
            // By a kill, by interrupt() (SIGINT or SIGTERM, e.g. `restart` stopping us) or by an rclcpp shutdown.
            RCLCPP_WARN(get_logger(), "Mission '%s' %s.", parameters.mission.c_str(),
                        vehicle.silent ? "killed" : "interrupted");
            state = StatusMsg::STOPPED;
        }
        tree->haltTree();
        MissionClock::resume();
        if (!rclcpp::ok()) {
            return;  // nothing left to publish on
        }
        // An interrupted run is not over: `restart` may have died, and its successor carries on with it.
        progress.over = !interrupted || vehicle.silent;
        for (const TaskRecord &record : progress.tasks) {
            RCLCPP_INFO(get_logger(), "  %-16s %-12s %5.0f s", record.name.c_str(), toStr(record.state),
                        record.duration);
        }
        // Not taken off by itself: the officials' clock stops while the vehicle is fetched, and in practice starts
        // anew.
        RCLCPP_INFO(get_logger(), "The run took %.0f of %.0f s: for another one in the same slot, set run_time.",
                    elapsed(), parameters.run_time);
        if (vehicle.surfacing() || let_go) {
            // However it ended: the divers see it, and reach for the kill switch. Or once more, after a command that
            // was on its way.
            vehicle.goLimp();
        } else {
            // Don't leave a velocity running. Submerged, as a breach outside the octagon ends a run.
            vehicle.stop();
        }
        report();
    }
    // The process exits next, which could drop the stop before sub_control has it.
    vehicle.flush();
}

bool MissionNode::lettingGo() {
    const std::lock_guard<std::mutex> lock(state_mutex);
    if (!vehicle.limp || vehicle.silent || vehicle.answered()) {
        return false;
    }
    // Not while a pose reset is on its way, which may have begun another run.
    if (vehicle.unanswered() && !reset_to_come()) {
        vehicle.resend();
    }
    return true;
}

void MissionNode::execute() {
    if (!tree) {
        RCLCPP_ERROR(get_logger(), "No mission tree loaded.");
        return;
    }
    begin();
    while (rclcpp::ok() && !interrupted && step()) {
        // Unlocked, so the callbacks get in.
        MissionClock::sleep(TICK);
    }
    finish();
    // Somebody reaches for the vehicle next. A sub_control that is coming back from a crash would take hold of it, if
    // nobody told that one to let go.
    const auto deadline = std::chrono::steady_clock::now() + LET_GO_WAIT;
    while (rclcpp::ok() && !interrupted && lettingGo()) {
        if (std::chrono::steady_clock::now() > deadline) {
            RCLCPP_ERROR(get_logger(), "sub_control does not say that it let go of the vehicle: kill it first.");
            break;
        }
        std::this_thread::sleep_for(TICK);
    }
}

bool MissionNode::run() {
    // Load first so XML mistakes surface at launch, before the sub is unkilled.
    if (!load_mission()) {
        return false;
    }
    if (!activate()) {
        RCLCPP_INFO(get_logger(), "Interrupted before mission '%s' started.", parameters.mission.c_str());
        return true;
    }
    execute();

    if (groot_publisher && state != StatusMsg::STOPPED) {
        const auto deadline = std::chrono::steady_clock::now() + GROOT_LINGER;
        while (!interrupted && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(100ms);
        }
    }
    return true;
}
