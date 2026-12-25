#include "sub_sim_sensors/sim_imu_remapper.hpp"

#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "sensor_msgs/msg/imu.hpp"

#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Vector3.hpp>

#include <cmath>
#include <stdexcept>

SimIMURemapper::SimIMURemapper(const rclcpp::NodeOptions& options) : Node("sim_imu_remapper", options) {
    imu_link_ = this->declare_parameter("imu_link", "imu_link");
    // Counter-clockwise: what it adds to every turn, as a share of it, and how it turns by itself [rad/s].
    gyro_scale_ = this->declare_parameter("gyro_scale", 0.0);
    gyro_drift_ = this->declare_parameter("gyro_drift", 0.0);
    if (!std::isfinite(gyro_scale_) || !std::isfinite(gyro_drift_)) {
        throw std::invalid_argument("gyro_scale and gyro_drift must be finite");
    }

    subscriber_ = this->create_subscription<sensor_msgs::msg::Imu>(
        "sim/imu", 10, [this](sensor_msgs::msg::Imu::SharedPtr msg) { imu_callback(msg); });

    publisher_ = this->create_publisher<sensor_msgs::msg::Imu>("imu/data", 10);
}

// Without a magnetometer nothing takes back what the gyro got wrong.
double SimIMURemapper::heading_error(const double yaw, const rclcpp::Time& stamp) {
    if (!start_) {
        start_ = stamp;
        yaw_ = yaw;
    }
    turned_ += std::remainder(yaw - yaw_, 2.0 * M_PI);
    yaw_ = yaw;
    return gyro_scale_ * turned_ + gyro_drift_ * (stamp - *start_).seconds();
}

void SimIMURemapper::imu_callback(const sensor_msgs::msg::Imu::SharedPtr msg_ned) {
    sensor_msgs::msg::Imu msg_enu{};

    msg_enu.header = msg_ned->header;
    msg_enu.header.frame_id = imu_link_;

    // World NED -> ENU: (x,y,z) -> (y,x,-z).
    static const tf2::Matrix3x3 T_world(0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0);

    // Body -> FLU. The IMU is fixed to base_link_ned: X=Right, Y=Back, Z=Down (NOT FRD), so (x,y,z) -> (-y,-x,-z).
    static const tf2::Matrix3x3 T_body(0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0);

    // Body-fixed vectors need only T_body.
    tf2::Vector3 accel_ned(msg_ned->linear_acceleration.x, msg_ned->linear_acceleration.y,
                           msg_ned->linear_acceleration.z);
    tf2::Vector3 accel_flu = T_body * accel_ned;
    msg_enu.linear_acceleration.x = accel_flu.x();
    msg_enu.linear_acceleration.y = accel_flu.y();
    msg_enu.linear_acceleration.z = accel_flu.z();

    tf2::Vector3 gyro_ned(msg_ned->angular_velocity.x, msg_ned->angular_velocity.y, msg_ned->angular_velocity.z);
    tf2::Vector3 gyro_flu = T_body * gyro_ned;
    msg_enu.angular_velocity.x = gyro_flu.x();
    msg_enu.angular_velocity.y = gyro_flu.y();
    msg_enu.angular_velocity.z = (1.0 + gyro_scale_) * gyro_flu.z() + gyro_drift_;

    tf2::Quaternion q_ned(msg_ned->orientation.x, msg_ned->orientation.y, msg_ned->orientation.z,
                          msg_ned->orientation.w);

    const tf2::Matrix3x3 R_enu = T_world * tf2::Matrix3x3(q_ned) * T_body;
    tf2::Quaternion q_enu;
    R_enu.getRotation(q_enu);
    q_enu.normalize();
    const double yaw = std::atan2(R_enu[1][0], R_enu[0][0]);
    q_enu = tf2::Quaternion(tf2::Vector3(0.0, 0.0, 1.0), heading_error(yaw, msg_ned->header.stamp)) * q_enu;
    msg_enu.orientation.x = q_enu.x();
    msg_enu.orientation.y = q_enu.y();
    msg_enu.orientation.z = q_enu.z();
    msg_enu.orientation.w = q_enu.w();

    // The scenario's noise is the same on all three axes, however they are turned.
    msg_enu.linear_acceleration_covariance = msg_ned->linear_acceleration_covariance;
    msg_enu.angular_velocity_covariance = msg_ned->angular_velocity_covariance;
    msg_enu.orientation_covariance = msg_ned->orientation_covariance;

    publisher_->publish(msg_enu);
}

RCLCPP_COMPONENTS_REGISTER_NODE(SimIMURemapper)
