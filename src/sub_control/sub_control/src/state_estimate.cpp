#include "sub_control/state_estimate.hpp"

#include "sub_control/arming.hpp"
#include "sub_control/rotations.hpp"

#include <tf2_eigen/tf2_eigen.hpp>

#include <algorithm>
#include <utility>

namespace sub_control {

namespace {

constexpr double DEPTH_FRESH = 2.0;     // [s]
constexpr double ALTITUDE_FRESH = 1.0;  // [s]
constexpr double GYRO_FRESH = 0.2;      // [s]
constexpr double IMU_FRESH = 0.1;       // [s]

template <class T>
T eigen(const auto& msg) {
    T value;
    tf2::fromMsg(msg, value);
    return value;
}

// A zero quaternion stays zero, which would read as level at yaw 0.
bool is_rotation(const Eigen::Quaterniond& normalized) { return normalized.norm() > 0.5; }

double variance(double value) { return std::isfinite(value) ? value : std::numeric_limits<double>::infinity(); }

}

void StateEstimate::start_from(const RunState& run) {
    odometry_.ekf = run.ekf;
    odometry_.state.position = {run.x, run.y, 0.0};
    odometry_.state.orientation = quaternion_from_rpy({0.0, 0.0, run.yaw});
}

std::optional<EkfOdometry> StateEstimate::read(const nav_msgs::msg::Odometry& msg, const PublisherId& ekf) const {
    const auto& pose = msg.pose.pose;
    const auto& twist = msg.twist.twist;
    const VehicleState state{eigen<Eigen::Vector3d>(pose.position), eigen<Eigen::Quaterniond>(pose.orientation),
                             eigen<Eigen::Vector3d>(twist.linear), eigen<Eigen::Vector3d>(twist.angular)};
    if (!state.position.allFinite() || !is_rotation(state.orientation) || !state.linear_velocity.allFinite() ||
        !state.angular_velocity.allFinite()) {
        return std::nullopt;
    }
    return EkfOdometry{
        .stamp = stamp_of(msg.header),
        .ekf = ekf,
        .odom_frame = msg.header.frame_id,
        .base_frame = msg.child_frame_id,
        .state = state,
        .x_variance = variance(msg.pose.covariance[0]),
        .z_variance = variance(msg.pose.covariance[14]),
        .xy_velocity_variance = std::max(variance(msg.twist.covariance[0]), variance(msg.twist.covariance[7])),
    };
}

void StateEstimate::update(EkfOdometry next) {
    if (age(gyro_time_) <= GYRO_FRESH) {
        next.state.angular_velocity = odometry_.state.angular_velocity;
    }
    odometry_ = std::move(next);
}

bool StateEstimate::update(const sensor_msgs::msg::Imu& msg, const std::optional<Eigen::Quaterniond>& imu_to_base) {
    const auto rates = eigen<Eigen::Vector3d>(msg.angular_velocity);
    const auto orientation = eigen<Eigen::Quaterniond>(msg.orientation);
    if (!rates.allFinite() || !is_rotation(orientation)) {
        return false;
    }
    imu_time_ = stamp_of(msg.header);
    if (imu_to_base) {
        odometry_.state.angular_velocity = *imu_to_base * rates;
        imu_heading_ = yaw_of(orientation * imu_to_base->conjugate());
        gyro_time_ = imu_time_;
    }
    return true;
}

void StateEstimate::update_altitude(const sensor_msgs::msg::Range& msg) {
    if (std::isfinite(msg.range) && msg.range >= msg.min_range && msg.range <= msg.max_range) {
        altitude_ = msg.range;
        altitude_time_ = stamp_of(msg.header);
    }
}

double StateEstimate::imu_heading(const rclcpp::Time& stamp) const {
    const double elapsed = gyro_time_ ? (stamp - *gyro_time_).seconds() : NAN;
    if (!(std::fabs(elapsed) <= IMU_FRESH)) {
        return NAN;
    }
    return imu_heading_ + elapsed * (state().orientation * state().angular_velocity).z();
}

Measured StateEstimate::measured() const {
    return {.attitude = imu_age() <= limits_.imu.thrusters_off_after,
            .xy = dvl_heard() && odometry_.xy_velocity_variance <= limits_.dvl.xy_feedback_off_above,
            .z = odometry_.z_variance <= limits_.depth.z_feedback_off_above,
            .depth_heard = depth_age() <= DEPTH_FRESH};
}

bool StateEstimate::altitude_fresh() const { return altitude_age() <= ALTITUDE_FRESH; }

rclcpp::Time StateEstimate::stamp_of(const std_msgs::msg::Header& header) const {
    const rclcpp::Time stamp(header.stamp);
    return stamp.nanoseconds() == 0 ? clock_->now() : stamp;
}

double StateEstimate::age(const std::optional<rclcpp::Time>& stamp) const {
    return message_age(stamp ? std::optional(stamp->seconds()) : std::nullopt, clock_->now().seconds(),
                       limits_.max_stamp_lead);
}

}
