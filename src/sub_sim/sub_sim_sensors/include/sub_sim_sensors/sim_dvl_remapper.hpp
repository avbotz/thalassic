#ifndef SUB_SIM_SENSORS_SIM_DVL_REMAPPER_HPP_
#define SUB_SIM_SENSORS_SIM_DVL_REMAPPER_HPP_

#include "geometry_msgs/msg/twist_with_covariance_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/range.hpp"
#include "stonefish_ros2/msg/dvl.hpp"

#include <optional>
#include <random>
#include <string>

namespace sub_sim_sensors {

// Stonefish DVL -> what the Water Linked driver publishes: dvl/velocity (EKF) and altitude (range to the bottom), off
// as a run's errors have it. Readings without bottom lock are dropped, as on the vehicle.
class SimDVLRemapper : public rclcpp::Node {
   public:
    explicit SimDVLRemapper(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
    void dvl_callback(const stonefish_ros2::msg::DVL& msg);

   private:
    bool in_gap(double t);

    std::string dvl_link_;
    double scale_, turn_, gap_;
    std::mt19937_64 random_;
    std::exponential_distribution<double> until_gap_;  // [s] from the end of one to the next
    std::optional<double> next_gap_;                   // [s] when it begins; never without a value
    rclcpp::Subscription<stonefish_ros2::msg::DVL>::SharedPtr subscriber_;
    rclcpp::Publisher<geometry_msgs::msg::TwistWithCovarianceStamped>::SharedPtr vel_publisher_;
    rclcpp::Publisher<sensor_msgs::msg::Range>::SharedPtr altitude_publisher_;
};

}  // namespace sub_sim_sensors

#endif  // SUB_SIM_SENSORS_SIM_DVL_REMAPPER_HPP_
