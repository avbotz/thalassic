#pragma once

#include "sub_mission/mission_clock.hpp"
#include "sub_mission/nodes/commands.hpp"

#include <chrono>

#include "behaviortree_cpp/bt_factory.h"
#include "rclcpp/rclcpp.hpp"

class MissionNode;

// False, with the reason logged, if the entry is missing or doesn't parse: fail rather than default, so a typo can't
// become a move to zero.
template <typename T>
bool readPort(const BT::TreeNode &node, const char *name, T &value, const rclcpp::Logger &logger) {
    const BT::Expected<T> result = node.getInput<T>(name);
    if (!result) {
        RCLCPP_ERROR(logger, "%s: input '%s': %s", node.name().c_str(), name, result.error().c_str());
        return false;
    }
    value = result.value();
    return true;
}

inline BT::PortsList::value_type moveTimeoutPort() {
    return BT::InputPort<int>("timeout_msec", 0, "Maximum wait before FAILURE; 0 scales it with the size of the move");
}

// timeout_msec if positive, else moveTimeout(); on the mission clock, so sim time in simulation.
inline MissionClock::time_point moveDeadline(const int timeout_msec, const double horizontal, const double vertical,
                                             const double angle) {
    const auto timeout =
        timeout_msec > 0 ? std::chrono::milliseconds(timeout_msec) : moveTimeout(horizontal, vertical, angle);
    return MissionClock::now() + timeout;
}

void registerPosSetpointAction(BT::BehaviorTreeFactory &factory, MissionNode &node,
                               SetpointPublisher::SharedPtr setpoint_publisher, rclcpp::Clock::SharedPtr clock,
                               rclcpp::Logger logger);
void registerVelocitySetpointAction(BT::BehaviorTreeFactory &factory, MissionNode &node,
                                    SetpointPublisher::SharedPtr setpoint_publisher, rclcpp::Clock::SharedPtr clock,
                                    rclcpp::Logger logger);
void registerAltitudeSetpointAction(BT::BehaviorTreeFactory &factory, MissionNode &node,
                                    SetpointPublisher::SharedPtr setpoint_publisher, rclcpp::Clock::SharedPtr clock,
                                    rclcpp::Logger logger);
void registerAttSetpointAction(BT::BehaviorTreeFactory &factory, MissionNode &node,
                               SetpointPublisher::SharedPtr setpoint_publisher, rclcpp::Clock::SharedPtr clock,
                               rclcpp::Logger logger);
void registerAngularVelocitySetpointAction(BT::BehaviorTreeFactory &factory, MissionNode &node,
                                           SetpointPublisher::SharedPtr setpoint_publisher,
                                           rclcpp::Clock::SharedPtr clock, rclcpp::Logger logger);
// MoveRelative and MoveRelativePos.
void registerMoveRelativeAction(BT::BehaviorTreeFactory &factory, MissionNode &node,
                                SetpointPublisher::SharedPtr setpoint_publisher, rclcpp::Clock::SharedPtr clock,
                                rclcpp::Logger logger);
void registerNavigateToTransformAction(BT::BehaviorTreeFactory &factory, MissionNode &node,
                                       SetpointPublisher::SharedPtr setpoint_publisher, rclcpp::Clock::SharedPtr clock,
                                       rclcpp::Logger logger);
void registerTimedVelocityAction(BT::BehaviorTreeFactory &factory, MissionNode &node,
                                 SetpointPublisher::SharedPtr setpoint_publisher, rclcpp::Clock::SharedPtr clock,
                                 rclcpp::Logger logger);
void registerAddAttSetpointAction(BT::BehaviorTreeFactory &factory, MissionNode &node,
                                  SetpointPublisher::SharedPtr setpoint_publisher, rclcpp::Clock::SharedPtr clock,
                                  rclcpp::Logger logger);
void registerSpinAction(BT::BehaviorTreeFactory &factory, MissionNode &node,
                        SetpointPublisher::SharedPtr setpoint_publisher, rclcpp::Clock::SharedPtr clock,
                        rclcpp::Logger logger);
void registerWaitUntilHitAction(BT::BehaviorTreeFactory &factory, MissionNode &node, rclcpp::Logger logger);
void registerSavePoseAction(BT::BehaviorTreeFactory &factory, MissionNode &node, rclcpp::Logger logger);
void registerStopAction(BT::BehaviorTreeFactory &factory, MissionNode &node, rclcpp::Logger logger);
void registerOctagonSurfaceSweepAction(BT::BehaviorTreeFactory &factory, MissionNode &node,
                                       SetpointPublisher::SharedPtr setpoint_publisher, rclcpp::Clock::SharedPtr clock,
                                       rclcpp::Logger logger);
void registerActuatorActions(BT::BehaviorTreeFactory &factory, MissionNode &node, rclcpp::Logger logger);
