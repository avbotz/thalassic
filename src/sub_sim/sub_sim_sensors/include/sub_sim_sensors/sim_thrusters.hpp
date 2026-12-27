#ifndef SUB_SIM_SENSORS_SIM_THRUSTERS_HPP_
#define SUB_SIM_SENSORS_SIM_THRUSTERS_HPP_

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "sub_control_interfaces/msg/thruster_command.hpp"
// Generated from src/sim_thrusters_parameters.yaml.
#include "sub_sim_sensors/sim_thrusters_parameters.hpp"

#include <optional>

namespace sub_sim_sensors {

// Stands in for sub_low, the firmware and the ESCs: control/thrusters -> sim/thruster_setpoints, scaled by a
// runtime-settable per-thruster `effectiveness` for fault injection (0 dead, 0.5 half thrust). Like sub_low, stops
// every thruster when commands stop or go stale. ESC lag is the rotor dynamics in layout.scn.j2.
class SimThrusters : public rclcpp::Node {
   public:
    static constexpr int NUM_THRUSTERS = 8;

    explicit SimThrusters(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

   private:
    void command_callback(const sub_control_interfaces::msg::ThrusterCommand& msg);

    sim_thrusters::ParamListener param_listener_;
    std::optional<rclcpp::Time> command_stamp_;  // the last command's; none once stopped

    rclcpp::Subscription<sub_control_interfaces::msg::ThrusterCommand>::SharedPtr command_sub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr setpoint_pub_;
    rclcpp::TimerBase::SharedPtr watchdog_;
};

}  // namespace sub_sim_sensors

#endif  // SUB_SIM_SENSORS_SIM_THRUSTERS_HPP_
