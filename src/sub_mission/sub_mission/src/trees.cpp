#include "sub_mission/trees.hpp"

#include <chrono>
#include <cmath>
#include <exception>
#include <filesystem>
#include <map>
#include <regex>
#include <stdexcept>
#include <utility>
#include <variant>

#include "nodes/nodes.hpp"
#include "sub_mission/resources.hpp"

using namespace std::chrono_literals;

namespace sub_mission {

namespace {

class TraceLogger : public BT::StatusChangeLogger {
   public:
    TraceLogger(BT::TreeNode* root, rclcpp::Logger logger) : BT::StatusChangeLogger(root), logger_(std::move(logger)) {}

    void callback(BT::Duration, const BT::TreeNode& node, const BT::NodeStatus previous,
                  const BT::NodeStatus status) override {
        // A reactive parent asks its conditions at every tick: those answers are no news.
        const bool news = node.type() == BT::NodeType::ACTION || previous == BT::NodeStatus::RUNNING;
        const bool starts = status == BT::NodeStatus::RUNNING && previous == BT::NodeStatus::IDLE;
        if (status == BT::NodeStatus::FAILURE && news && !is_repeated(failed_, node)) {
            RCLCPP_WARN(logger_, "%s failed", path(node).c_str());
        } else if (starts && node.type() == BT::NodeType::SUBTREE && !is_repeated(started_, node)) {
            RCLCPP_INFO(logger_, "Starting %s", path(node).c_str());
        }
    }

    void flush() override {}

   private:
    using Times = std::map<std::uint16_t, MissionClock::time_point>;

    static bool is_repeated(Times& last, const BT::TreeNode& node) {
        const auto now = MissionClock::now();
        const auto [entry, first] = last.try_emplace(node.UID(), now);
        return !first && now - std::exchange(entry->second, now) < 250ms;
    }

    // Gate/in_front rather than Gate::1/in_front.
    static std::string path(const BT::TreeNode& node) {
        static const std::regex uid("::[0-9]+");
        return std::regex_replace(node.fullPath(), uid, "");
    }

    rclcpp::Logger logger_;
    Times failed_;
    Times started_;
};

BT::Blackboard::Ptr make_blackboard(const MissionParameters& parameters) {
    auto blackboard = BT::Blackboard::create();
    for (const auto& [name, value] : parameters.measures()) {
        blackboard->set(name, value);
    }
    blackboard->set("role", parameters.role);
    blackboard->set("left_role", parameters.left_role);
    blackboard->set("panel_read", 0);
    blackboard->set("side", 1.0);
    blackboard->set("passed_unseen", 0.0);
    blackboard->set("grabber", parameters.has("grabber") ? 1 : 0);
    blackboard->set("objects", 0.0);
    blackboard->set("surfaced", 0);
    blackboard->set("start_heading", parameters.start_heading);
    blackboard->set("home_x", 0.0);
    blackboard->set("home_y", 0.0);
    blackboard->set("home_yaw", std::isfinite(parameters.start_heading) ? parameters.start_heading : 0.0);
    blackboard->set("torpedo", 0);
    blackboard->set("marker", 0);
    blackboard->set("filled", std::string());
    blackboard->set("time_left", parameters.run_time);
    return blackboard;
}

BT::Tree load(const MissionParameters& parameters, Mission& mission) {
    const std::string path = mission_path(parameters.mission);
    if (!std::filesystem::exists(path)) {
        std::string known;
        for (const std::string& name : available_missions()) {
            known += " " + name;
        }
        throw std::invalid_argument("there is no " + path + ", but:" + known);
    }
    BT::BehaviorTreeFactory factory;
    register_nodes(factory, mission);
    factory.registerBehaviorTreeFromFile(project_file());
    // Last, so that an explicit path's trees win.
    return factory.createTreeFromFile(path, make_blackboard(parameters));
}

}

void register_nodes(BT::BehaviorTreeFactory& factory, Mission& mission) {
    register_motion_nodes(factory, mission);
    register_prop_nodes(factory, mission);
    register_actuator_nodes(factory, mission);
    register_task_nodes(factory, mission);
}

MissionTree::MissionTree(const MissionParameters& parameters, Mission& mission)
    : mission_(mission), tree_(load(parameters, mission)) {
    log_ = std::make_unique<TraceLogger>(tree_.rootNode(), mission.logger);
}

void MissionTree::publish_to_groot(const unsigned port) {
    try {
        groot_ = std::make_unique<BT::Groot2Publisher>(tree_, port);
        RCLCPP_INFO(mission_.logger, "Groot2 live view on port %u.", port);
    } catch (const std::exception& error) {
        RCLCPP_WARN(mission_.logger, "Groot2 live view unavailable on port %u (%s); running without it.", port,
                    error.what());
    }
}

BT::NodeStatus MissionTree::tick() {
    refresh_blackboard();
    // tickOnce() would go on while a node asks to be woken, as each retry does.
    return tree_.tickExactlyOnce();
}

void MissionTree::refresh_blackboard() {
    constexpr int NONE_LEFT = 2;
    const auto next = [this](const char* kind, const char* device) {
        return mission_.parameters().has(device) ? mission_.payload.next(kind) : NONE_LEFT;
    };
    const auto blackboard = tree_.rootBlackboard();
    blackboard->set("time_left", mission_.time_left());
    blackboard->set("torpedo", next("torpedo", "torpedoes"));
    blackboard->set("marker", next("marker", "droppers"));
    blackboard->set("left_role", mission_.left_role());
    const Prop* gate = mission_.surroundings.prop("gate");
    blackboard->set("panel_read", gate != nullptr && !left_panel(*gate).empty() ? 1 : 0);
}

BlackboardEntries MissionTree::blackboard() {
    BlackboardEntries entries;
    const auto blackboard = tree_.rootBlackboard();
    for (const auto& name : blackboard->getKeys()) {
        const std::string key(name);
        const auto entry = blackboard->getAnyLocked(key);
        if (entry->isNumber()) {
            entries[key] = entry->cast<double>();
        } else if (entry->isString()) {
            entries[key] = entry->cast<std::string>();
        }
    }
    return entries;
}

void MissionTree::restore_blackboard(const BlackboardEntries& entries) {
    for (const auto& [key, entry] : entries) {
        std::visit([&](const auto& value) { tree_.rootBlackboard()->set(key, value); }, entry);
    }
}

}
