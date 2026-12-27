#ifndef SUB_SIM_SENSORS_SIM_KILL_SWITCH_HPP_
#define SUB_SIM_SENSORS_SIM_KILL_SWITCH_HPP_

#include <chrono>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"

namespace sub_sim_sensors {

// Kills for the first seconds, then releases. After that, sim/kill_switch is forwarded to kill_switch, a release late,
// as the ESCs take a while to start.
class SimKillSwitch : public rclcpp::Node {
   public:
    explicit SimKillSwitch(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

   private:
    void sim_callback(const std_msgs::msg::Bool& msg);
    void release_after(std::chrono::seconds delay);
    void publish(bool killed);

    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr sim_sub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr pub_;
    rclcpp::TimerBase::SharedPtr release_timer_;
    bool startup_done_{false};
};

}  // namespace sub_sim_sensors

#endif  // SUB_SIM_SENSORS_SIM_KILL_SWITCH_HPP_
