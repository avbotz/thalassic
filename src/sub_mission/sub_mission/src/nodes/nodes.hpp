#pragma once

#include <string>

#include "behaviortree_cpp/bt_factory.h"
#include "sub_mission/mission.hpp"

namespace sub_mission {

void register_motion_nodes(BT::BehaviorTreeFactory& factory, Mission& mission);
void register_prop_nodes(BT::BehaviorTreeFactory& factory, Mission& mission);
void register_actuator_nodes(BT::BehaviorTreeFactory& factory, Mission& mission);
void register_task_nodes(BT::BehaviorTreeFactory& factory, Mission& mission);

template <class Base>
class MissionAction : public Base {
   public:
    MissionAction(const std::string& name, const BT::NodeConfig& config, Mission& mission)
        : Base(name, config), mission_(mission) {}

   protected:
    // A typo fails the node rather than becoming a move to zero.
    template <typename T>
    bool read(const char* port, T& value) const {
        const BT::Result result = this->getInput(port, value);
        if (!result) {
            RCLCPP_ERROR(logger(), "%s: %s", this->name().c_str(), result.error().c_str());
        }
        return result.has_value();
    }

    BT::NodeStatus refuse(const std::string& why) const {
        RCLCPP_ERROR(logger(), "%s: %s.", this->name().c_str(), why.c_str());
        return BT::NodeStatus::FAILURE;
    }

    const rclcpp::Logger& logger() const { return mission_.logger; }

    Mission& mission_;
    Vehicle& vehicle_ = mission_.vehicle;
    const Surroundings& surroundings_ = mission_.surroundings;
};

}
