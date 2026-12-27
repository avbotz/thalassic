#ifndef SUB_SIM_SENSORS_SERVO_HPP_
#define SUB_SIM_SENSORS_SERVO_HPP_

#include <chrono>
#include <functional>
#include <list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <rmw/types.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

namespace sub_sim_sensors {

// Joints of the simulated vehicle, turned at a service's request as sub_low does: the answer comes once the servo has
// had time to move, on the node's clock. What a turned joint lets go of or grips is the simulator's part
// (layout.scn.j2).
class Servo {
   public:
    Servo(rclcpp::Node& node, std::vector<std::string> joints)
        : node_(node),
          joints_(std::move(joints)),
          setpoint_pub_(node.create_publisher<sensor_msgs::msg::JointState>("sim/joint_setpoints", 10)) {}

    // Turns the joints to `angles` [rad], and answers the request `header` with `message` when they are there.
    template <class Service>
    void turn(const std::vector<double>& angles, const std::shared_ptr<rclcpp::Service<Service>>& service,
              const std::shared_ptr<rmw_request_id_t>& header, const std::string& message) {
        sensor_msgs::msg::JointState setpoint;
        setpoint.header.stamp = node_.now();
        setpoint.name = joints_;
        setpoint.position = angles;
        setpoint_pub_->publish(setpoint);

        timers_.remove_if([](const rclcpp::TimerBase::SharedPtr& timer) { return timer->is_canceled(); });
        timers_.push_back(node_.create_timer(MOVE_TIME, [service, header, message](rclcpp::TimerBase& timer) {
            timer.cancel();
            respond(service, header, true, message);
        }));
    }

    template <class Service>
    static void respond(const std::shared_ptr<rclcpp::Service<Service>>& service,
                        const std::shared_ptr<rmw_request_id_t>& header, bool success, const std::string& message) {
        typename Service::Response response;
        response.success = success;
        response.message = message;
        service->send_response(*header, response);
    }

   private:
    static constexpr std::chrono::seconds MOVE_TIME{1};  // sub_low's SERVO_TIME

    rclcpp::Node& node_;
    std::vector<std::string> joints_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr setpoint_pub_;
    std::list<rclcpp::TimerBase::SharedPtr> timers_;
};

}  // namespace sub_sim_sensors

#endif  // SUB_SIM_SENSORS_SERVO_HPP_
