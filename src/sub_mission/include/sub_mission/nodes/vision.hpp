#pragma once

#include "behaviortree_cpp/bt_factory.h"
#include "rclcpp/rclcpp.hpp"
#include "sub_mission/nodes/commands.hpp"

class MissionNode;

// Perception BT leaves, defined in src/nodes/vision.cpp (https://sw.avbotz.com/thalassic/mission).
void registerVisionNodes(BT::BehaviorTreeFactory &factory, MissionNode &node, rclcpp::Logger logger,
                         SetpointPublisher::SharedPtr setpoint_publisher, rclcpp::Clock::SharedPtr clock);
