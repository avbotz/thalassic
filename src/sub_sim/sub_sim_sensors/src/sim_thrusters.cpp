#include "sub_sim_sensors/sim_thrusters.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

#include "rclcpp_components/register_node_macro.hpp"

using namespace std::chrono_literals;

namespace sub_sim_sensors {

namespace {
constexpr double MAX_COMMAND = 1.0;      // sub_low's cap on |normalized command|
constexpr double COMMAND_TIMEOUT = 0.5;  // [s] as sub_low's
}  // namespace

SimThrusters::SimThrusters(const rclcpp::NodeOptions& options)
    : Node("sim_thrusters", options), param_listener_(get_node_parameters_interface(), get_logger()) {
    command_sub_ = this->create_subscription<sub_control_interfaces::msg::ThrusterCommand>(
        "control/thrusters", rclcpp::QoS(1).best_effort(),  // as sub_low
        [this](const sub_control_interfaces::msg::ThrusterCommand& msg) { command_callback(msg); });
    setpoint_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>("sim/thruster_setpoints", 10);
    watchdog_ = this->create_timer(100ms, [this]() {
        if (command_stamp_ && (this->now() - *command_stamp_).seconds() > COMMAND_TIMEOUT) {
            RCLCPP_ERROR(this->get_logger(), "no thruster commands for %.1f s: stopping all thrusters",
                         COMMAND_TIMEOUT);
            command_stamp_.reset();
            setpoint_pub_->publish(std_msgs::msg::Float64MultiArray().set__data(std::vector<double>(NUM_THRUSTERS)));
        }
    });
}

void SimThrusters::command_callback(const sub_control_interfaces::msg::ThrusterCommand& msg) {
    const rclcpp::Time stamp(msg.header.stamp);
    // Like sub_low: a command that took too long to get here is not acted on.
    const double age = (this->now() - stamp).seconds();
    if (age > COMMAND_TIMEOUT) {
        RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "ignoring a thruster command %.2f s old",
                              age);
        return;
    }
    const std::vector<double> effectiveness = param_listener_.get_params().effectiveness;
    // Once for each command: the simulator waits for them (its max_setpoint_age).
    std_msgs::msg::Float64MultiArray setpoints;
    for (int i = 0; i < NUM_THRUSTERS; ++i) {
        // A NaN or inf stops the thruster, as sub_low does on the vehicle.
        double command = msg.command[i];
        if (!std::isfinite(command)) {
            RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "thruster %d commanded %f: stopping it",
                                  i, command);
            command = 0.0;
        }
        setpoints.data.push_back(effectiveness[i] * std::clamp(command, -MAX_COMMAND, MAX_COMMAND));
    }
    command_stamp_ = stamp;
    setpoint_pub_->publish(setpoints);
}

}  // namespace sub_sim_sensors

RCLCPP_COMPONENTS_REGISTER_NODE(sub_sim_sensors::SimThrusters)
