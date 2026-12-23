#include "sub_sim_sensors/sim_pressure_to_depth.hpp"

#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/fluid_pressure.hpp"
#include "tf2/LinearMath/Quaternion.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {
constexpr double GRAVITY_M_S2 = 9.81;
constexpr double ATTITUDE_TIMEOUT = 0.5;  // [s]
}  // anonymous namespace

SimPressureToDepth::SimPressureToDepth(const rclcpp::NodeOptions& options) : Node("sim_pressure_to_depth", options) {
    water_density_kg_m3_ = this->declare_parameter("water_density_kg_m3", 1000.0);
    frame_id_ = this->declare_parameter("frame_id", "odom");
    child_frame_id_ = this->declare_parameter("child_frame_id", "base_link");
    z_variance_ = this->declare_parameter("z_variance", 0.01);
    const auto position = this->declare_parameter("sensor_position", std::vector<double>{0.0, 0.0, 0.0});
    if (!(water_density_kg_m3_ > 0.0) || !(z_variance_ > 0.0)) {
        throw std::invalid_argument("water_density_kg_m3 and z_variance must be positive");
    }
    if (position.size() != 3 || !std::ranges::all_of(position, [](double v) { return std::isfinite(v); })) {
        throw std::invalid_argument("sensor_position must be x, y, z in base_link");
    }
    sensor_position_ = tf2::Vector3(position[0], position[1], position[2]);

    odometry_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        "odometry/filtered", 10, [this](const nav_msgs::msg::Odometry& msg) { odometry_ = msg; });
    pressure_sub_ = this->create_subscription<sensor_msgs::msg::FluidPressure>(
        "sim/pressure", 5, [this](const sensor_msgs::msg::FluidPressure& msg) { pressure_callback(msg); });
    publisher_ = this->create_publisher<nav_msgs::msg::Odometry>("odometry/depth", rclcpp::SensorDataQoS());
}

double SimPressureToDepth::sensor_height(const rclcpp::Time& stamp) const {
    if (!odometry_ || std::abs((stamp - rclcpp::Time(odometry_->header.stamp)).seconds()) > ATTITUDE_TIMEOUT) {
        return sensor_position_.z();
    }
    const auto& q = odometry_->pose.pose.orientation;
    const double height = tf2::quatRotate(tf2::Quaternion(q.x, q.y, q.z, q.w), sensor_position_).z();
    // The state estimate, which this depth goes into, would never get rid of a NaN of its own.
    return std::isfinite(height) ? height : sensor_position_.z();
}

void SimPressureToDepth::pressure_callback(const sensor_msgs::msg::FluidPressure& msg) {
    // Stonefish reports gauge pressure (zero at the surface), not absolute.
    const double depth = std::max(0.0, msg.fluid_pressure / (water_density_kg_m3_ * GRAVITY_M_S2));

    nav_msgs::msg::Odometry odom;
    odom.header.stamp = msg.header.stamp;
    odom.header.frame_id = frame_id_;
    odom.child_frame_id = child_frame_id_;
    // Depth is positive down; ENU z is up.
    odom.pose.pose.position.z = -depth - sensor_height(msg.header.stamp);
    odom.pose.pose.orientation.w = 1.0;
    odom.pose.covariance[14] = z_variance_;
    publisher_->publish(odom);
}

RCLCPP_COMPONENTS_REGISTER_NODE(SimPressureToDepth)
