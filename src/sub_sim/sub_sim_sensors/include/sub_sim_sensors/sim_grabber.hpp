#ifndef SUB_SIM_SENSORS_SIM_GRABBER_HPP_
#define SUB_SIM_SENSORS_SIM_GRABBER_HPP_

#include <rclcpp/rclcpp.hpp>
#include <sub_driver_interfaces/srv/set_grabber.hpp>

#include "sub_sim_sensors/servo.hpp"

namespace sub_sim_sensors {

// set_grabber as sub_low serves it.
class SimGrabber : public rclcpp::Node {
   public:
    explicit SimGrabber(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

   private:
    using SetGrabber = sub_driver_interfaces::srv::SetGrabber;

    Servo servo_;
    rclcpp::Service<SetGrabber>::SharedPtr set_grabber_srv_;
};

}  // namespace sub_sim_sensors

#endif  // SUB_SIM_SENSORS_SIM_GRABBER_HPP_
