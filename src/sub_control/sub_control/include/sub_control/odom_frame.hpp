#pragma once

#include "sub_control/controller.hpp"

#include <optional>

#include <Eigen/Geometry>

namespace sub_control {

struct EstimateStep {
    VehicleState last;
    VehicleState next;
    double elapsed{0.0};   // [s]
    double distance{0.5};  // [m]
    bool restarted{false};
};

// The new odom's origin in the old one, if `step` cannot be the vehicle's own way.
std::optional<Eigen::Isometry2d> frame_jump(const EstimateStep& step, std::optional<double> heading);

// Follows odom's origin through a run: the EKF moves it when it restarts, jumps or is asked to.
class OdomFrame {
   public:
    OdomFrame() = default;
    explicit OdomFrame(double heading_offset);

    void follow(const EstimateStep& step, double imu_heading);
    void learn_heading(double odom_heading, double imu_heading);
    void forget_heading() { heading_offset_.reset(); }
    double heading_offset() const;

    const std::optional<Eigen::Isometry2d>& jump() const { return jump_; }

    const Eigen::Isometry2d& origin() const { return origin_; }
    void keep_origin();
    void move_origin_to(const VehicleState& state);
    // Turns origin() to what the IMU says, which is exact however fast the vehicle turned.
    void settle(double odom_heading, double imu_heading);
    void announced() { jump_.reset(); }

   private:
    Eigen::Isometry2d jump_or_identity() const { return jump_.value_or(Eigen::Isometry2d::Identity()); }

    std::optional<double> heading_offset_;
    std::optional<Eigen::Isometry2d> jump_;
    Eigen::Isometry2d origin_{Eigen::Isometry2d::Identity()};
};

}
