#pragma once

#include <string>

#include "behaviortree_cpp/bt_factory.h"
#include "sub_mission/mission_node.hpp"

namespace sub_mission {

void registerMotionNodes(BT::BehaviorTreeFactory &factory, MissionNode &mission);
void registerPropNodes(BT::BehaviorTreeFactory &factory, MissionNode &mission);
void registerActuatorNodes(BT::BehaviorTreeFactory &factory, MissionNode &mission);
void registerTaskNodes(BT::BehaviorTreeFactory &factory, MissionNode &mission);

// A node that reads or commands the vehicle. Register with factory.registerNodeType<T>(id, std::ref(mission)).
template <class Base>
class MissionAction : public Base {
   public:
    MissionAction(const std::string &name, const BT::NodeConfig &config, MissionNode &mission)
        : Base(name, config), mission(mission) {}

   protected:
    // False, with the reason logged, if the port's entry is missing or doesn't parse: a typo fails the node rather than
    // becoming a move to zero.
    template <typename T>
    bool read(const char *port, T &value) const {
        const BT::Result result = this->getInput(port, value);
        if (!result) {
            RCLCPP_ERROR(logger(), "%s: %s", this->name().c_str(), result.error().c_str());
        }
        return result.has_value();
    }

    // Why a node that was asked for something impossible fails.
    BT::NodeStatus refuse(const std::string &why) const {
        RCLCPP_ERROR(logger(), "%s: %s.", this->name().c_str(), why.c_str());
        return BT::NodeStatus::FAILURE;
    }

    rclcpp::Logger logger() const { return mission.get_logger(); }

    MissionNode &mission;
    Vehicle &vehicle = mission.vehicle;
};

}  // namespace sub_mission
