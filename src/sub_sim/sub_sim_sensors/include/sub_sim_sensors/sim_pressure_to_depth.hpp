#ifndef SUB_SIM_SENSORS_SIM_PRESSURE_TO_DEPTH_HPP_
#define SUB_SIM_SENSORS_SIM_PRESSURE_TO_DEPTH_HPP_

#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/fluid_pressure.hpp"
#include "tf2/LinearMath/Vector3.hpp"

#include <optional>
#include <string>

namespace sub_sim_sensors {

// Stonefish's pressure -> odometry/depth as sub_low publishes it: the depth of base_link, not of the sensor above and
// behind it, which robot_localization would not know. That takes the attitude, from the latest odometry/filtered.
class SimPressureToDepth : public rclcpp::Node {
   public:
    explicit SimPressureToDepth(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

   private:
    void pressure_callback(const sensor_msgs::msg::FluidPressure& msg);
    // How far the sensor is above base_link [m]: level while there is no recent attitude.
    double sensor_height(const rclcpp::Time& stamp) const;

    std::string frame_id_;
    std::string child_frame_id_;
    double z_variance_;
    tf2::Vector3 sensor_position_;  // in base_link (FLU) [m]
    std::optional<nav_msgs::msg::Odometry> odometry_;

    rclcpp::Subscription<sensor_msgs::msg::FluidPressure>::SharedPtr pressure_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odometry_sub_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr publisher_;
};

}  // namespace sub_sim_sensors

#endif  // SUB_SIM_SENSORS_SIM_PRESSURE_TO_DEPTH_HPP_
