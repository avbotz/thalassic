#include "sub_serial_drivers/depth_publisher.hpp"

#include <cmath>

#include <tf2/LinearMath/Quaternion.hpp>

namespace sub_serial_drivers {

namespace {
constexpr double ATTITUDE_LIFETIME = 0.5;  // [s]
}

DepthPublisher::DepthPublisher(rclcpp::Node& node, const Settings& settings)
    : sensor_position_(settings.sensor_position.at(0), settings.sensor_position.at(1), settings.sensor_position.at(2)),
      estimate_sub_(node.create_subscription<nav_msgs::msg::Odometry>(
          "odometry/filtered", rclcpp::QoS(1).best_effort(),
          [this](const nav_msgs::msg::Odometry& msg) { estimate_ = msg; })),
      depth_pub_(node.create_publisher<nav_msgs::msg::Odometry>("odometry/depth", rclcpp::SystemDefaultsQoS())) {
    depth_.header.frame_id = settings.odom_frame;
    depth_.child_frame_id = settings.base_frame;
    depth_.pose.pose.orientation.w = 1.0;
    depth_.pose.covariance[14] = settings.z_variance;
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
    // The estimate, which this depth goes into, would never get rid of a NaN of its own.
    return std::isfinite(height) ? height : level;
}

}
