#ifndef SUB_SIM_SENSORS_SIM_TORPEDO_LAUNCHER_HPP_
#define SUB_SIM_SENSORS_SIM_TORPEDO_LAUNCHER_HPP_

#include <memory>

#include <rclcpp/rclcpp.hpp>
#include <sub_driver_interfaces/srv/launch_torpedo.hpp>

#include "sub_sim_sensors/servo.hpp"

namespace sub_sim_sensors {

// launch_torpedo as sub_low serves it. One servo opens tube 0 and, further on, tube 1. The simulator cannot reload.
class SimTorpedoLauncher : public rclcpp::Node {
   public:
    explicit SimTorpedoLauncher(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

   private:
    using LaunchTorpedo = sub_driver_interfaces::srv::LaunchTorpedo;

    void launch_callback(const std::shared_ptr<rmw_request_id_t>& header, const LaunchTorpedo::Request& request);

    Servo servo_;
    bool torpedo_0_loaded_ = true;
    rclcpp::Service<LaunchTorpedo>::SharedPtr launch_srv_;
};

}  // namespace sub_sim_sensors

#endif  // SUB_SIM_SENSORS_SIM_TORPEDO_LAUNCHER_HPP_
