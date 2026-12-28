#pragma once

#include <optional>
#include <string>
#include <vector>

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2/LinearMath/Vector3.hpp>

namespace sub_serial_drivers {

// Publishes base_link's depth on odometry/depth, by a sensor whose height above it depends on odometry/filtered.
class DepthPublisher {
   public:
    struct Settings {
        std::string odom_frame;
        std::string base_frame;
        std::vector<double> sensor_position;  // [m] in base_frame
        double z_variance;                    // [m^2]
    };

    DepthPublisher(rclcpp::Node& node, const Settings& settings);

    void publish(double sensor_depth, const rclcpp::Time& stamp);

   private:
    double sensor_height(const rclcpp::Time& stamp) const;

    tf2::Vector3 sensor_position_;
    nav_msgs::msg::Odometry depth_;
    std::optional<nav_msgs::msg::Odometry> estimate_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr estimate_sub_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr depth_pub_;
};

}
