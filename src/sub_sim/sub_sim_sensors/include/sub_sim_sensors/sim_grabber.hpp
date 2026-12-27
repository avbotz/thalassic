#ifndef SUB_SIM_SENSORS_SIM_GRABBER_HPP_
#define SUB_SIM_SENSORS_SIM_GRABBER_HPP_

#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <sub_driver_interfaces/srv/set_grabber.hpp>
#include <tf2/LinearMath/Transform.hpp>
#include <tf2/LinearMath/Vector3.hpp>

#include "sub_sim_sensors/servo.hpp"

namespace sub_sim_sensors {

// set_grabber as sub_low serves it. Stonefish cannot grip reliably by friction, so jaws that have closed on an object
// glue it to the robot where it is, and opening them lets go. Positions are ground truth: sim/odometry and
// /sim/objects/<object>/odometry (the objects' middles).
class SimGrabber : public rclcpp::Node {
   public:
    explicit SimGrabber(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

   private:
    using SetGrabber = sub_driver_interfaces::srv::SetGrabber;
    using SetBool = std_srvs::srv::SetBool;

    // Something the scenario lets the grabber pick up (a glue to the robot, inactive).
    struct Graspable {
        rclcpp::Client<SetBool>::SharedPtr glue;
        rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odometry_sub;
        std::optional<tf2::Vector3> position;  // world_ned
    };

    void set_grabber_callback(const rmw_request_id_t& header, const SetGrabber::Request& request);
    void command_jaws(bool open);
    // Once the jaws have closed: holds what is between them, if anything.
    void close_on(const rmw_request_id_t& header);
    // Calls `name`'s glue, then answers the request with `message` if that worked.
    void set_glue(const std::string& name, bool hold, const rmw_request_id_t& header, const std::string& message);
    // The graspable closest to the grasp point and its distance; no name if there is nothing to grab.
    std::pair<std::string, double> closest_graspable() const;
    // Ends a request, once the servo has had time to move.
    void answer(const rmw_request_id_t& header, bool success, const std::string& message);

    Servo servo_{*this};
    rclcpp::Service<SetGrabber>::SharedPtr set_grabber_srv_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_setpoint_pub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr vehicle_sub_;

    std::vector<std::string> joints_;  // of the left and the right jaw
    tf2::Vector3 grasp_point_;         // in base_link_ned
    std::map<std::string, Graspable> graspables_;
    std::optional<tf2::Transform> vehicle_;  // base_link_ned in world_ned
    std::string held_;
    bool busy_ = false;
};

}  // namespace sub_sim_sensors

#endif  // SUB_SIM_SENSORS_SIM_GRABBER_HPP_
