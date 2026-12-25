#include "sub_sim_sensors/sim_thrusters.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <stdexcept>
#include <vector>

#include "rcl_interfaces/msg/set_parameters_result.hpp"
#include "rclcpp_components/register_node_macro.hpp"

using namespace std::chrono_literals;

namespace {
constexpr double MAX_COMMAND = 1.0;      // sub_low's cap on |normalized command|
constexpr double COMMAND_TIMEOUT = 0.5;  // [s] as sub_low's
}  // anonymous namespace

SimThrusters::SimThrusters(const rclcpp::NodeOptions& options) : Node("sim_thrusters", options) {
    const auto valid = [](const std::vector<double>& shares) {
        return shares.size() == NUM_THRUSTERS &&
               std::ranges::all_of(shares, [](double share) { return share >= 0.0 && share <= 1.0; });
    };
    const std::string wrong = std::format("effectiveness must be {} doubles in [0, 1]", NUM_THRUSTERS);
    effectiveness_ = this->declare_parameter("effectiveness", std::vector<double>(NUM_THRUSTERS, 1.0));
    if (!valid(effectiveness_)) {
        throw std::invalid_argument(wrong);
    }
    param_cb_handle_ =
        this->add_on_set_parameters_callback([this, valid, wrong](const std::vector<rclcpp::Parameter>& params) {
            rcl_interfaces::msg::SetParametersResult result;
            for (const auto& param : params) {
                if (param.get_name() != "effectiveness") {
                    continue;
                }
                result.successful = valid(param.as_double_array());
                if (!result.successful) {
                    result.reason = wrong;
                    return result;
                }
                effectiveness_ = param.as_double_array();
                RCLCPP_WARN(this->get_logger(), "thruster effectiveness now %s", param.value_to_string().c_str());
            }
            result.successful = true;
            return result;
        });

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
    const rclcpp::Time now = this->now();
    const rclcpp::Time stamp(msg.header.stamp, now.get_clock_type());
    // Like sub_low: a command that took too long to get here is not acted on.
    const double age = (now - stamp).seconds();
    if (age > COMMAND_TIMEOUT) {
        RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "ignoring a thruster command %.2f s old",
                              age);
        return;
    }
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
        setpoints.data.push_back(effectiveness_[i] * std::clamp(command, -MAX_COMMAND, MAX_COMMAND));
    }
    command_stamp_ = stamp;
    setpoint_pub_->publish(setpoints);
}

RCLCPP_COMPONENTS_REGISTER_NODE(SimThrusters)
