#include <chrono>
#include <functional>
#include <string>

#include "nodes.hpp"
#include "sub_mission/mission_clock.hpp"

namespace {

// Waits until sub_vision has seen the prop min_seen times.
class WaitForProp : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {BT::InputPort<std::string>("prop", "Prop name, as sub_vision publishes it"),
                BT::InputPort<unsigned>("min_seen", 5, "Sightings that count as found"),
                BT::InputPort<int>("timeout_msec", 5000, "FAILURE after this long")};
    }

    BT::NodeStatus onStart() override {
        int timeout_msec = 0;
        if (!read("prop", prop) || !read("min_seen", min_seen) || !read("timeout_msec", timeout_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        deadline = MissionClock::now() + std::chrono::milliseconds(timeout_msec);
        return onRunning();
    }

    BT::NodeStatus onRunning() override {
        if (mission.prop(prop, min_seen) != nullptr) {
            RCLCPP_INFO(logger(), "%s: found the %s.", name().c_str(), prop.c_str());
            return BT::NodeStatus::SUCCESS;
        }
        if (MissionClock::now() >= deadline) {
            RCLCPP_WARN(logger(), "%s: no %s found.", name().c_str(), prop.c_str());
            return BT::NodeStatus::FAILURE;
        }
        return BT::NodeStatus::RUNNING;
    }

    void onHalted() override {}

   private:
    std::string prop;
    unsigned min_seen = 0;
    MissionClock::time_point deadline;
};

// Waits for sub_vision to read the gate's panels, then gives the y of the lane under the role's.
class ChooseGateLane : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {BT::OutputPort<double>("y", "The lane's y in the gate's frame (left positive)"),
                BT::InputPort<std::string>("role", "{@role}", "SURVEY or SEARCH"),
                BT::InputPort<double>("offset", 0.74, "Meters from the middle to a lane's center"),
                BT::InputPort<int>("timeout_msec", 15000, "FAILURE after this long")};
    }

    BT::NodeStatus onStart() override {
        int timeout_msec = 0;
        if (!read("role", role) || !read("offset", offset) || !read("timeout_msec", timeout_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        deadline = MissionClock::now() + std::chrono::milliseconds(timeout_msec);
        return onRunning();
    }

    BT::NodeStatus onRunning() override {
        if (const MissionNode::Prop *gate = mission.prop("gate")) {
            for (const auto &label : gate->labels) {
                if (label.value == role && (label.key == "left_panel" || label.key == "right_panel")) {
                    const bool left = label.key == "left_panel";
                    setOutput("y", left ? offset : -offset);
                    RCLCPP_INFO(logger(), "%s: %s is on the %s.", name().c_str(), role.c_str(),
                                left ? "left" : "right");
                    return BT::NodeStatus::SUCCESS;
                }
            }
        }
        if (MissionClock::now() >= deadline) {
            RCLCPP_WARN(logger(), "%s: the gate's panels were not read.", name().c_str());
            return BT::NodeStatus::FAILURE;
        }
        return BT::NodeStatus::RUNNING;
    }

    void onHalted() override {}

   private:
    std::string role;
    double offset = 0.0;
    MissionClock::time_point deadline;
};

}  // namespace

void registerPropNodes(BT::BehaviorTreeFactory &factory, MissionNode &mission) {
    factory.registerNodeType<WaitForProp>("WaitForProp", std::ref(mission));
    factory.registerNodeType<ChooseGateLane>("ChooseGateLane", std::ref(mission));
}
