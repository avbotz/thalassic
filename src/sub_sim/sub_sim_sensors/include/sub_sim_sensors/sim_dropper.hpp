#ifndef SIM_DROPPER_HPP_
#define SIM_DROPPER_HPP_

#include <array>
#include <optional>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <sub_driver_interfaces/srv/set_dropper.hpp>

#include "sub_sim_sensors/servo.hpp"

// set_dropper as sub_low serves it. Each dropper's ball (dropper_ball_<id> in layout.scn.j2) is glued in place. One
// servo turns the gate under both; the opened dropper's ball is let go once the gate has passed release_angle. The
// simulator cannot reload.
class SimDropper : public rclcpp::Node {
   public:
    explicit SimDropper(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

   private:
    using SetDropper = sub_driver_interfaces::srv::SetDropper;
    using SetBool = std_srvs::srv::SetBool;

    struct Ball {
        rclcpp::Client<SetBool>::SharedPtr glue;
        bool held = true;
    };

    void set_dropper_callback(const rmw_request_id_t& header, const SetDropper::Request& request);
    void joint_state_callback(const sensor_msgs::msg::JointState& msg);
    void release(size_t id);

    Servo servo_{*this};
    std::string joint_name_;
    double open_position_{0.0};  // [rad]
    double release_angle_{0.0};  // [rad]
    std::array<Ball, 2> balls_;
    std::optional<size_t> opening_;  // the dropper whose ball goes once the gate has turned

    rclcpp::Service<SetDropper>::SharedPtr set_dropper_srv_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_setpoint_pub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
};

#endif  // SIM_DROPPER_HPP_
