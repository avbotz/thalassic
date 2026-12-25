#include "sub_sim_sensors/sim_grabber.hpp"

#include <chrono>
#include <format>
#include <limits>
#include <vector>

#include "geometry_msgs/msg/pose.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "tf2/LinearMath/Quaternion.hpp"

using namespace std::chrono_literals;

namespace {
constexpr auto JAW_TIME = 300ms;       // from open to closed
constexpr double CLOSED_ANGLE = 0.8;   // [rad] of the left jaw, the right one's is the negative
constexpr double GRASP_RADIUS = 0.05;  // [m] how far from the grasp point an object's middle may be

tf2::Transform to_transform(const geometry_msgs::msg::Pose& pose) {
    const auto& p = pose.position;
    const auto& q = pose.orientation;
    return tf2::Transform(tf2::Quaternion(q.x, q.y, q.z, q.w), tf2::Vector3(p.x, p.y, p.z));
}
}  // anonymous namespace

SimGrabber::SimGrabber(const rclcpp::NodeOptions& options) : Node("sim_grabber", options) {
    joints_ = {this->declare_parameter<std::string>("left_joint", "left_grabber_joint"),
               this->declare_parameter<std::string>("right_joint", "right_grabber_joint")};
    // Where between the jaws an object is held, in base_link_ned [m].
    const auto point = this->declare_parameter<std::vector<double>>("grasp_point", {0.0, 0.0, 0.0});
    grasp_point_ = tf2::Vector3(point.at(0), point.at(1), point.at(2));
    // What the scenario lets it pick up. An empty list has no type for a launch file, which passes an empty name.
    for (const std::string& name : this->declare_parameter<std::vector<std::string>>("objects", {})) {
        if (name.empty()) {
            continue;
        }
        Graspable& graspable = graspables_[name];
        graspable.glue = this->create_client<SetBool>(std::format("sim/grasp/{}/glue", name));
        graspable.odometry_sub = this->create_subscription<nav_msgs::msg::Odometry>(
            std::format("/sim/objects/{}/odometry", name), 10, [&graspable](const nav_msgs::msg::Odometry& msg) {
                const auto& p = msg.pose.pose.position;
                graspable.position = tf2::Vector3(p.x, p.y, p.z);
            });
    }

    joint_setpoint_pub_ = this->create_publisher<sensor_msgs::msg::JointState>("sim/joint_setpoints", 10);
    vehicle_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        "sim/odometry", 10, [this](const nav_msgs::msg::Odometry& msg) { vehicle_ = to_transform(msg.pose.pose); });

    set_grabber_srv_ = this->create_service<SetGrabber>(
        "set_grabber",
        [this](const std::shared_ptr<rmw_request_id_t> header, const std::shared_ptr<SetGrabber::Request> request) {
            set_grabber_callback(*header, *request);
        });
}

void SimGrabber::set_grabber_callback(const rmw_request_id_t& header, const SetGrabber::Request& request) {
    if (busy_) {
        Servo::respond(set_grabber_srv_, header, false, "the grabber is busy with the last request");
        return;
    }
    busy_ = true;
    command_jaws(request.open);
    if (!request.open) {
        servo_.after(JAW_TIME, [this, header]() { close_on(header); });
    } else if (held_.empty()) {
        answer(header, true, "grabber opened");
    } else {
        set_glue(held_, false, header, "grabber opened, let go of " + held_);
    }
}

void SimGrabber::close_on(const rmw_request_id_t& header) {
    if (!held_.empty()) {
        answer(header, true, "grabber closed, still holding " + held_);
        return;
    }
    const auto [closest, distance] = closest_graspable();
    if (closest.empty()) {
        answer(header, true, "grabber closed on nothing: there is nothing to grab");
    } else if (distance > GRASP_RADIUS) {
        answer(header, true,
               std::format("grabber closed on nothing: {} is {:.2f} m from the grasp point", closest, distance));
    } else {
        set_glue(closest, true, header, "grabber closed on " + closest);
    }
}

void SimGrabber::command_jaws(bool open) {
    const double angle = open ? 0.0 : CLOSED_ANGLE;
    sensor_msgs::msg::JointState setpoint;
    setpoint.header.stamp = this->now();
    setpoint.name = joints_;
    setpoint.position = {angle, -angle};
    joint_setpoint_pub_->publish(setpoint);
}

void SimGrabber::set_glue(const std::string& name, bool hold, const rmw_request_id_t& header,
                          const std::string& message) {
    const Graspable& graspable = graspables_.at(name);
    if (!graspable.glue->service_is_ready()) {
        answer(header, false, "the simulator does not offer the glue of " + name);
        return;
    }
    auto request = std::make_shared<SetBool::Request>();
    request->data = hold;
    graspable.glue->async_send_request(
        request, [this, name, hold, header, message](rclcpp::Client<SetBool>::SharedFuture future) {
            const auto result = future.get();
            if (!result->success) {
                answer(header, false, "the glue of " + name + " failed: " + result->message);
                return;
            }
            held_ = hold ? name : "";
            RCLCPP_INFO(this->get_logger(), "%s", message.c_str());
            answer(header, true, message);
        });
}

std::pair<std::string, double> SimGrabber::closest_graspable() const {
    std::pair<std::string, double> closest{"", std::numeric_limits<double>::infinity()};
    if (!vehicle_) {
        RCLCPP_WARN(this->get_logger(), "No ground truth on sim/odometry yet, so nothing to grab.");
        return closest;
    }
    for (const auto& [name, graspable] : graspables_) {
        if (!graspable.position) {
            continue;
        }
        // In base_link_ned.
        const double distance = (vehicle_->inverse() * *graspable.position).distance(grasp_point_);
        if (distance < closest.second) {
            closest = {name, distance};
        }
    }
    return closest;
}

void SimGrabber::answer(const rmw_request_id_t& header, bool success, const std::string& message) {
    servo_.after(Servo::SERVO_TIME, [this, header, success, message]() {
        busy_ = false;
        Servo::respond(set_grabber_srv_, header, success, message);
    });
}

RCLCPP_COMPONENTS_REGISTER_NODE(SimGrabber)
