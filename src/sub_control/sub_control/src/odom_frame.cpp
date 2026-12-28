#include "sub_control/odom_frame.hpp"

#include "sub_control/rotations.hpp"

#include <algorithm>
#include <cmath>

namespace sub_control {

namespace {

constexpr double COAST_TIME = 1.0;  // [s]
constexpr double HEADING_OFFSET_GAIN = 0.01;

Eigen::Isometry2d planar(const Eigen::Vector3d& position, double yaw) {
    return Eigen::Translation2d(position.head<2>()) * Eigen::Rotation2Dd(yaw);
}

double heading_after(const VehicleState& state, double elapsed) {
    const Eigen::Vector3d turned = state.angular_velocity * elapsed;
    return yaw_of(state.orientation * Eigen::Quaterniond(Eigen::AngleAxisd(turned.norm(), turned.stableNormalized())));
}

}

std::optional<Eigen::Isometry2d> frame_jump(const EstimateStep& step, std::optional<double> heading) {
    const double elapsed = std::clamp(step.elapsed, 0.0, COAST_TIME);
    const Eigen::Vector3d moved = step.last.orientation * (step.last.linear_velocity * elapsed);
    const double off = (step.next.position - step.last.position - moved).head<2>().norm();
    if (!step.restarted && off <= step.distance + moved.head<2>().norm()) {
        return std::nullopt;
    }
    return planar(step.last.position + moved, heading.value_or(heading_after(step.last, elapsed))) *
           planar(step.next.position, yaw_of(step.next.orientation)).inverse();
}

OdomFrame::OdomFrame(double heading_offset) {
    if (std::isfinite(heading_offset)) {
        heading_offset_ = heading_offset;
    }
}

void OdomFrame::follow(const EstimateStep& step, double imu_heading) {
    std::optional<double> heading;
    if (heading_offset_ && std::isfinite(imu_heading)) {
        heading = imu_heading + *heading_offset_;
    }
    if (const auto jump = frame_jump(step, heading)) {
        jump_ = jump_or_identity() * *jump;
    }
}

void OdomFrame::learn_heading(double odom_heading, double imu_heading) {
    const double offset = wrap_angle(odom_heading - imu_heading);
    if (!std::isfinite(offset) || jump_) {
        return;
    }
    // Slowly: for a while the EKF does not know of an IMU that was gone.
    heading_offset_ =
        heading_offset_ ? *heading_offset_ + HEADING_OFFSET_GAIN * wrap_angle(offset - *heading_offset_) : offset;
}

double OdomFrame::heading_offset() const { return heading_offset_.value_or(NAN); }

void OdomFrame::keep_origin() { origin_ = jump_or_identity(); }

void OdomFrame::move_origin_to(const VehicleState& state) {
    origin_ = jump_or_identity() * planar(state.position, yaw_of(state.orientation));
}

void OdomFrame::settle(double odom_heading, double imu_heading) {
    const double offset = wrap_angle(odom_heading - imu_heading);
    if (heading_offset_ && std::isfinite(offset)) {
        origin_.linear() = Eigen::Rotation2Dd(*heading_offset_ - offset).toRotationMatrix();
        heading_offset_ = offset;
    } else {
        heading_offset_.reset();
    }
}

}
