#ifndef SIM_IMU_REMAPPER_HPP_
#define SIM_IMU_REMAPPER_HPP_

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/imu.hpp"

#include <optional>
#include <string>

// Stonefish IMU -> what the NaviGuider's driver publishes: imu/data, with a gyro that is off as a run's errors have it.
class SimIMURemapper : public rclcpp::Node {
   public:
    explicit SimIMURemapper(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
    void imu_callback(const sensor_msgs::msg::Imu::SharedPtr msg);

   private:
    double heading_error(double yaw, const rclcpp::Time& stamp);

    std::string imu_link_;
    double gyro_scale_, gyro_drift_;
    std::optional<rclcpp::Time> start_;  // of the readings
    double yaw_ = 0.0, turned_ = 0.0;  // the last one's, and how far that is from the first one's, whole turns included
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr subscriber_;
    rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr publisher_;
};

#endif  // SIM_IMU_REMAPPER_HPP_
