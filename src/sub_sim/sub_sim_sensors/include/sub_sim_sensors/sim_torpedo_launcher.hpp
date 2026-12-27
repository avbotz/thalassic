#ifndef SUB_SIM_SENSORS_SIM_TORPEDO_LAUNCHER_HPP_
#define SUB_SIM_SENSORS_SIM_TORPEDO_LAUNCHER_HPP_

#include <array>
#include <memory>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <sub_driver_interfaces/srv/launch_torpedo.hpp>

#include "sub_sim_sensors/servo.hpp"

namespace sub_sim_sensors {

// launch_torpedo as sub_low serves it. Each torpedo (layout.scn.j2) is glued in its tube; opening the tube lets go of
// it and pushes it out in place of the spring. The simulator cannot reload.
class SimTorpedoLauncher : public rclcpp::Node {
   public:
    explicit SimTorpedoLauncher(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

   private:
    using LaunchTorpedo = sub_driver_interfaces::srv::LaunchTorpedo;
    using SetBool = std_srvs::srv::SetBool;

    struct Tube {
        rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr force;
        rclcpp::Client<SetBool>::SharedPtr glue;
        bool loaded = true;
    };

    void launch_callback(const rmw_request_id_t& header, const LaunchTorpedo::Request& request);
    void release(size_t id, const rmw_request_id_t& header);

    Servo servo_{*this};
    std::array<Tube, 2> tubes_;
    rclcpp::Service<LaunchTorpedo>::SharedPtr launch_srv_;
};

}  // namespace sub_sim_sensors

#endif  // SUB_SIM_SENSORS_SIM_TORPEDO_LAUNCHER_HPP_
