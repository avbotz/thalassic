#pragma once

#include <optional>

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2/LinearMath/Vector3.hpp>

namespace sub_serial_drivers {

class DepthPublisher {
   public:
    explicit DepthPublisher(rclcpp::Node& node);

    void publish(double sensor_depth, const rclcpp::Time& stamp);

   private:
    double sensor_height(const rclcpp::Time& stamp) const;

    tf2::Vector3 sensor_position_;  // [m] in base_link
    nav_msgs::msg::Odometry depth_;
    std::optional<nav_msgs::msg::Odometry> estimate_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr estimate_sub_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr depth_pub_;
};

}
