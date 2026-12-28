#pragma once

#include <chrono>
#include <functional>
#include <list>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/fluid_pressure.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <sub_control_interfaces/msg/thruster_command.hpp>
#include <sub_driver_interfaces/srv/launch_torpedo.hpp>
#include <sub_driver_interfaces/srv/set_dropper.hpp>
#include <sub_driver_interfaces/srv/set_grabber.hpp>
#include <sub_serial_drivers/depth_publisher.hpp>

#include "sub_sim_drivers/sim_sub_low_parameters.hpp"

namespace sub_sim_drivers {

// Stands in for sub_low, the board and what that drives, in front of Stonefish.
class SimSubLow : public rclcpp::Node {
   public:
    explicit SimSubLow(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

   private:
    using ThrusterCommand = sub_control_interfaces::msg::ThrusterCommand;
    using LaunchTorpedo = sub_driver_interfaces::srv::LaunchTorpedo;
    using SetDropper = sub_driver_interfaces::srv::SetDropper;
    using SetGrabber = sub_driver_interfaces::srv::SetGrabber;
    using Answer = std::function<void(bool success, const std::string& message)>;

    void handle_kill_request(bool kill);
    void release_after(std::chrono::seconds delay);
    void publish_kill(bool killed);

    void drive_thrusters(const ThrusterCommand& msg);
    void stop_forgotten_thrusters();

    template <class Service>
    void serve(const std::string& name, std::function<void(const typename Service::Request&, const Answer&)> handle);
    void launch_torpedo(const LaunchTorpedo::Request& request, const Answer& answer);
    void set_dropper(const SetDropper::Request& request, const Answer& answer);
    void set_grabber(const SetGrabber::Request& request, const Answer& answer);
    void turn_servos(const std::map<std::string, double>& angles, const std::string& done, const Answer& answer);

    sim_sub_low::ParamListener param_listener_;
    const std::string robot_;

    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr kill_request_sub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr kill_pub_;
    rclcpp::TimerBase::SharedPtr release_timer_;
    bool started_up_{false};

    rclcpp::Subscription<ThrusterCommand>::SharedPtr thruster_sub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr thruster_pub_;
    rclcpp::TimerBase::SharedPtr thruster_watchdog_;
    std::optional<rclcpp::Time> last_command_;

    std::vector<rclcpp::ServiceBase::SharedPtr> services_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_pub_;
    std::list<rclcpp::TimerBase::SharedPtr> moves_;
    bool torpedo_0_loaded_{true};

    sub_serial_drivers::DepthPublisher depth_;
    rclcpp::Subscription<sensor_msgs::msg::FluidPressure>::SharedPtr pressure_sub_;
};

}
