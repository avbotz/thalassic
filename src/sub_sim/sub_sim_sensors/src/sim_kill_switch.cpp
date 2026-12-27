#include "sub_sim_sensors/sim_kill_switch.hpp"

#include <chrono>

#include "rclcpp_components/register_node_macro.hpp"

using namespace std::chrono_literals;

namespace sub_sim_sensors {

namespace {
constexpr auto STARTUP = 6s;      // killed at first, while the other nodes start
constexpr auto ESC_STARTUP = 3s;  // from a release until the ESCs run
}  // namespace

SimKillSwitch::SimKillSwitch(const rclcpp::NodeOptions& options) : Node("sim_kill_switch", options) {
    // Latched so sub_control gets the current state even if it subscribes late.
    pub_ = this->create_publisher<std_msgs::msg::Bool>("kill_switch", rclcpp::QoS(1).transient_local());
    // Volatile: a transient_local subscription never hears volatile publishers such as `ros2 topic pub` and Foxglove.
    sim_sub_ = this->create_subscription<std_msgs::msg::Bool>(
        "sim/kill_switch", 10, [this](const std_msgs::msg::Bool& msg) { sim_callback(msg); });
    publish(true);
    release_after(STARTUP);
}

void SimKillSwitch::release_after(std::chrono::seconds delay) {
    // On the simulation clock, without holding up the executor.
    release_timer_ = this->create_timer(delay, [this]() {
        release_timer_->cancel();  // once
        startup_done_ = true;
        publish(false);
    });
}

void SimKillSwitch::sim_callback(const std_msgs::msg::Bool& msg) {
    if (!startup_done_) {
        return;
    }
    // A kill (or another release) supersedes a release still waiting.
    release_timer_->cancel();
    if (msg.data) {
        publish(true);
    } else {
        release_after(ESC_STARTUP);
    }
}

void SimKillSwitch::publish(bool killed) {
    std_msgs::msg::Bool msg;
    msg.data = killed;
    pub_->publish(msg);
    RCLCPP_INFO(this->get_logger(), "kill switch %s", killed ? "ON" : "OFF");
}

}  // namespace sub_sim_sensors

RCLCPP_COMPONENTS_REGISTER_NODE(sub_sim_sensors::SimKillSwitch)
