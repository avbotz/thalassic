#include "sub_serial_drivers/depth_publisher.hpp"

#include <cmath>

#include <tf2/LinearMath/Quaternion.hpp>

#include "sub_serial_drivers/depth_publisher_parameters.hpp"

namespace sub_serial_drivers {

namespace {
constexpr double ATTITUDE_LIFETIME = 0.5;  // [s]
}

DepthPublisher::DepthPublisher(rclcpp::Node& node)
    : estimate_sub_(node.create_subscription<nav_msgs::msg::Odometry>(
          "odometry/filtered", rclcpp::QoS(1).best_effort(),
          [this](const nav_msgs::msg::Odometry& msg) { estimate_ = msg; })),
      depth_pub_(node.create_publisher<nav_msgs::msg::Odometry>("odometry/depth", rclcpp::SystemDefaultsQoS())) {
    const auto params =
        depth_publisher::ParamListener(node.get_node_parameters_interface(), node.get_logger()).get_params();
    const auto& position = params.depth_sensor_position;
    sensor_position_ = {position[0], position[1], position[2]};
    depth_.header.frame_id = params.depth_frame_id;
    depth_.child_frame_id = params.depth_child_frame_id;
    depth_.pose.pose.orientation.w = 1.0;
    depth_.pose.covariance[14] = params.depth_z_variance;
}

void DepthPublisher::publish(double sensor_depth, const rclcpp::Time& stamp) {
    depth_.header.stamp = stamp;
    depth_.pose.pose.position.z = -sensor_depth - sensor_height(stamp);
    depth_pub_->publish(depth_);
}

double DepthPublisher::sensor_height(const rclcpp::Time& stamp) const {
    const double level = sensor_position_.z();
    if (!estimate_ || std::abs((stamp - rclcpp::Time(estimate_->header.stamp)).seconds()) > ATTITUDE_LIFETIME) {
        return level;
    }
    const auto& q = estimate_->pose.pose.orientation;
    const double height = tf2::quatRotate(tf2::Quaternion(q.x, q.y, q.z, q.w), sensor_position_).z();
    return std::isfinite(height) ? height : level;
}

}
