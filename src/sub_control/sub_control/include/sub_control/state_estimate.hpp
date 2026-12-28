#pragma once

#include "sub_control/controller.hpp"
#include "sub_control/run_marker.hpp"
#include "sub_control/sub_control_parameters.hpp"

#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/range.hpp>

#include <cmath>
#include <limits>
#include <optional>
#include <string>

namespace sub_control {

struct EkfOdometry {
    std::optional<rclcpp::Time> stamp;
    PublisherId ekf{};
    std::string odom_frame;
    std::string base_frame;
    VehicleState state;
    double x_variance{0.0};                                                // [m^2]
    double z_variance{std::numeric_limits<double>::infinity()};            // [m^2]
    double xy_velocity_variance{std::numeric_limits<double>::infinity()};  // [m^2/s^2]
};

struct Measured {
    bool attitude{false};
    bool xy{false};
    bool z{false};
    bool depth_heard{false};
};

// Ages are by the messages' stamps [s].
class StateEstimate {
   public:
    using Limits = Params::Safety;

    explicit StateEstimate(rclcpp::Clock::SharedPtr clock) : clock_(std::move(clock)) {}
    void set_limits(const Limits& limits) { limits_ = limits; }
    void start_from(const RunState& run);

    std::optional<EkfOdometry> read(const nav_msgs::msg::Odometry& msg, const PublisherId& ekf) const;
    void update(EkfOdometry next);
    bool update(const sensor_msgs::msg::Imu& msg, const std::optional<Eigen::Quaterniond>& imu_to_base);
    void update_dvl(const geometry_msgs::msg::TwistWithCovarianceStamped& msg) { dvl_time_ = stamp_of(msg.header); }
    void update_depth(const nav_msgs::msg::Odometry& msg) { depth_time_ = stamp_of(msg.header); }
    void update_altitude(const sensor_msgs::msg::Range& msg);

    const EkfOdometry& odometry() const { return odometry_; }
    const VehicleState& state() const { return odometry_.state; }
    double imu_heading(const rclcpp::Time& stamp) const;
    double altitude() const { return altitude_; }
    double fresh_altitude() const { return altitude_fresh() ? altitude_ : NAN; }

    Measured measured() const;
    bool odometry_fresh() const { return odometry_age() <= limits_.odometry.thrusters_off_after; }
    bool altitude_fresh() const;
    bool dvl_heard() const { return dvl_age() <= limits_.dvl.xy_feedback_off_after; }

    double odometry_age() const { return age(odometry_.stamp); }
    double imu_age() const { return age(imu_time_); }
    double dvl_age() const { return age(dvl_time_); }
    double depth_age() const { return age(depth_time_); }
    double altitude_age() const { return age(altitude_time_); }

    rclcpp::Time stamp_of(const std_msgs::msg::Header& header) const;

   private:
    double age(const std::optional<rclcpp::Time>& stamp) const;

    rclcpp::Clock::SharedPtr clock_;
    Limits limits_;
    EkfOdometry odometry_;
    std::optional<rclcpp::Time> imu_time_;
    std::optional<rclcpp::Time> gyro_time_;
    double imu_heading_{NAN};
    std::optional<rclcpp::Time> dvl_time_;
    std::optional<rclcpp::Time> depth_time_;
    std::optional<rclcpp::Time> altitude_time_;
    double altitude_{NAN};  // [m]
};

}
