#ifndef SUB_SIM_SENSORS_SIM_DROPPER_HPP_
#define SUB_SIM_SENSORS_SIM_DROPPER_HPP_

#include <memory>

#include <rclcpp/rclcpp.hpp>
#include <sub_driver_interfaces/srv/set_dropper.hpp>

#include "sub_sim_sensors/servo.hpp"

namespace sub_sim_sensors {

// set_dropper as sub_low serves it. One servo turns the gate under both markers, one way for each. The simulator cannot
// reload.
class SimDropper : public rclcpp::Node {
   public:
    explicit SimDropper(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

   private:
    using SetDropper = sub_driver_interfaces::srv::SetDropper;

    void set_dropper_callback(const std::shared_ptr<rmw_request_id_t>& header, const SetDropper::Request& request);

    Servo servo_;
    rclcpp::Service<SetDropper>::SharedPtr set_dropper_srv_;
};

}  // namespace sub_sim_sensors

#endif  // SUB_SIM_SENSORS_SIM_DROPPER_HPP_
