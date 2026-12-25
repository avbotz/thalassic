#include "sub_control/safety.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <fstream>
#include <limits>
#include <system_error>

namespace {

// [s] A vehicle whose thrusters stopped coasts about this long.
constexpr double COAST = 1.0;

// A vehicle that is pulled at least this much [m/s], and for this long [s] does less than this share of it, is held.
// One that sets off, with half the thrust that it should have, does more; one that hovers is less far off its mark.
constexpr double HELD_ABOVE = 0.2;
constexpr double HELD_AFTER = 1.0;
constexpr double HELD_SHARE = 0.25;
// Without readings it is held where it was, but for so much [m] back from there and to the sides. The mission backs off
// by 0.5.
constexpr double BACK_FROM_IT = 0.1;
constexpr double BESIDE_IT = 0.5;
// Faster than this [m/s] it goes by itself.
constexpr double GOES = 0.1;

// Pushed so much farther [rad] off its reference's heading than it lately was by itself, something is in its way: by
// more if it was told to turn since the DVL's last reading, for each rad/s. In simulated runs one with nothing in its
// way was off by 0.02 more at most. What it did lately counts for less with each reading: one whose gains do not fit
// swings slowly.
constexpr double TURNED_BY = 0.1;
constexpr double TURNING = 0.4;
constexpr double KEPT = 0.99;
// So does a turn with each cycle, and is forgotten some seconds later.
constexpr double TURN_KEPT = 0.995;

// One that the DVL has go this much slower [m/s] than the EKF, in so many readings no further apart than this in time
// [s] and speed [m/s], was stopped by something. The DVL's delay alone, while it brakes or sets off, is half of it.
constexpr double STOPPED_BY = 0.2;
constexpr int ENOUGH = 3;
constexpr double STOPPED_WITHIN = 0.6;
constexpr double AGREE = 0.1;

Eigen::Isometry2d planar(const Eigen::Vector3d& position, double yaw) {
    return Eigen::Translation2d(position.head<2>()) * Eigen::Rotation2Dd(yaw);
}

double yaw_of(const Eigen::Quaterniond& q) { return rpy_from_quaternion(q).z(); }

}  // namespace

double message_age(const std::optional<double>& stamp, double now, double max_lead) {
    if (!stamp) {
        return std::numeric_limits<double>::infinity();
    }
    const double age = now - *stamp;
    if (age < -max_lead) {
        return std::numeric_limits<double>::infinity();
    }
    return age > 0.0 ? age : 0.0;
}

std::vector<std::string> arming_blockers(const ArmingInputs& inputs, const ArmingLimits& limits) {
    std::vector<std::string> blockers;
    if (limits.require_kill_cycle && !inputs.kill_cycle_seen) {
        blockers.emplace_back(
            "the kill switch was already released when sub_control started: engage it and release it again");
    }
    const auto check = [&blockers](const char* what, double age, double timeout) {
        if (!(age <= timeout)) {
            blockers.push_back(age == std::numeric_limits<double>::infinity()
                                   ? std::format("no {}", what)
                                   : std::format("{} is {:.1f} s old (limit {:.1f} s)", what, age, timeout));
        }
    };
    check("state estimate (odometry/filtered)", inputs.state_age, limits.state_timeout);
    check("IMU (imu/data)", inputs.imu_age, limits.attitude_timeout);
    check("depth (odometry/depth)", inputs.depth_age, limits.depth_timeout);
    if (inputs.depth_age <= limits.depth_timeout && !(inputs.z_variance <= limits.z_variance_max)) {
        blockers.push_back(
            std::format("depth: the state estimate does not take it up (z variance {:.3g} m^2, limit {:.3g})",
                        inputs.z_variance, limits.z_variance_max));
    }
    return blockers;
}

AxisRoles axis_roles(bool xy_measured, bool reckoned, bool z_measured, const std::array<bool, NUM_DOF>& controllable,
                     bool straight) {
    AxisRoles roles;
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        const bool measured = axis <= Y ? xy_measured : axis != Z || z_measured;
        const bool goes = axis <= Y ? (xy_measured || reckoned) && straight : measured && controllable[axis];
        roles.follows[axis] = !goes;
        roles.feedback[axis] = goes && measured && controllable[axis];
        roles.holds[axis] = goes && !measured && controllable[axis];
    }
    return roles;
}

void Hindrance::measured(double time, const Eigen::Vector2d& velocity, double estimated, const Eigen::Vector2d& pull) {
    const double speed = velocity.norm();
    const Reading reading{.time = time, .velocity = velocity, .slower = estimated - speed > STOPPED_BY};
    const bool agrees =
        last_ && last_->slower && time - last_->time <= STOPPED_WITHIN && (velocity - last_->velocity).norm() <= AGREE;
    agreeing_ = !reading.slower ? 0 : agrees ? agreeing_ + 1 : 1;
    told_ = false;
    last_ = reading;
    place_.reset();
    if (pull.norm() < HELD_ABOVE || speed > HELD_SHARE * pull.norm()) {
        since_.reset();
        way_.setZero();
        return;
    }
    since_ = since_.value_or(time);
    way_ = pull;
    away_ = false;
}

void Hindrance::turned(double now, double heading_error, double rate, const Eigen::Vector2d& pull) {
    if (!last_) {
        // Its silence begins here, if the DVL is never heard at all.
        last_ = Reading{.time = now};
    }
    if (heading_at_ != last_->time) {
        heading_at_ = last_->time;
        left_ = std::max(KEPT * left_, heading_error);
        right_ = std::min(KEPT * right_, heading_error);
        fastest_ = 0.0;
        pushed_ = by_heading_ = false;
    }
    fastest_ = std::max(TURN_KEPT * fastest_, std::abs(rate));
    const double limit = TURNED_BY + TURNING * fastest_;
    const double off = std::max(heading_error - left_, right_ - heading_error);
    // On the way back its heading swings over as it comes free, and nothing new is in its way there.
    const bool back = !away_ && pull.dot(way_) < 0.0;
    if (off < limit / 2.0) {
        pushed_ = false;
    } else if (off > limit && !pushed_ && !back && silent(now) && pull.norm() >= HELD_ABOVE) {
        pushed_ = by_heading_ = true;
        since_ = last_->time - HELD_AFTER;
        way_ = pull;
        place_.reset();
        away_ = false;
    }
    if (back && by_heading_) {
        since_.reset();
        by_heading_ = false;
    }
}

int Hindrance::stopped(double now) {
    const bool enough = agreeing_ >= ENOUGH || (agreeing_ == ENOUGH - 1 && silent(now));
    if (!enough || told_) {
        return 0;
    }
    told_ = true;
    if (since_) {
        since_ = std::min(*since_, last_->time - HELD_AFTER);
    }
    return std::min(agreeing_, ENOUGH);
}

bool Hindrance::holds(double now, const Eigen::Vector2d& at, const Eigen::Vector2d& pull) {
    away_ = away_ || (place_ && (at - *place_).norm() > BESIDE_IT);
    if (!since_ || last_->time - *since_ < HELD_AFTER || pull.dot(way_) <= 0.0) {
        return false;
    }
    if (silent(now)) {
        const Eigen::Vector2d off = at - place_.value_or(at);
        if (off.dot(way_.normalized()) < -BACK_FROM_IT || off.norm() > BESIDE_IT) {
            return false;
        }
        place_ = at;
    }
    against_ = way_;
    return true;
}

bool Hindrance::left(const Eigen::Vector2d& velocity, const Eigen::Vector2d& pull) {
    const double along = pull.dot(against_);
    // It is soon that fast on its way back as well, with its reference still beyond what held it.
    if (along == 0.0 || (along > 0.0 && velocity.dot(against_.normalized()) <= GOES)) {
        return false;
    }
    against_.setZero();
    return along < 0.0;
}

bool Hindrance::silent(double now) const { return last_ && now - last_->time > STOPPED_WITHIN; }

std::optional<Eigen::Isometry2d> frame_shift(const VehicleState& last, const VehicleState& next, double elapsed,
                                             bool restarted, std::optional<double> heading, double distance) {
    elapsed = std::clamp(elapsed, 0.0, COAST);
    const Eigen::Vector3d moved = last.orientation * (last.linear_velocity * elapsed);
    if (!restarted && (next.position - last.position - moved).head<2>().norm() <= distance + moved.head<2>().norm()) {
        return std::nullopt;
    }
    if (!heading) {
        const Eigen::Vector3d rotated = last.angular_velocity * elapsed;
        const Eigen::Quaterniond turn(Eigen::AngleAxisd(rotated.norm(), rotated.stableNormalized()));
        heading = yaw_of(last.orientation * turn);
    }
    return planar(last.position + moved, *heading) * planar(next.position, yaw_of(next.orientation)).inverse();
}

bool RunMarker::refresh(double uptime, const RunState& run) const {
    // Renamed into place, so a crash cannot leave half of one.
    std::filesystem::path next = path_;
    next += ".new";
    {
        std::ofstream file(next, std::ios::trunc);
        file << std::format("{:.3f} {} {:d} {:.4f} {:.4f} {:.4f} {:.5f} {:.5f}", uptime, run.pose_resets, run.commanded,
                            run.position.x(), run.position.y(), run.position.z(), run.yaw, run.heading_offset);
        for (const std::uint8_t byte : run.ekf) {
            file << ' ' << static_cast<int>(byte);
        }
        file << '\n';
        if (!file.flush()) {
            return false;
        }
    }
    std::error_code error;
    std::filesystem::rename(next, path_, error);
    return !error;
}

void RunMarker::clear() const {
    std::error_code error;
    std::filesystem::remove(path_, error);
}

std::optional<RunState> RunMarker::find(double uptime, double max_age) const {
    std::ifstream file(path_);
    double refreshed = 0.0;
    RunState run;
    std::string offset;  // which streams do not read as a number if it is NaN
    file >> refreshed >> run.pose_resets >> run.commanded >> run.position.x() >> run.position.y() >> run.position.z() >>
        run.yaw >> offset;
    for (std::uint8_t& byte : run.ekf) {
        int value = 0;
        file >> value;
        byte = static_cast<std::uint8_t>(value);
    }
    const double age = uptime - refreshed;
    if (!file || age < 0.0 || age >= max_age) {
        return std::nullopt;
    }
    run.heading_offset = std::strtod(offset.c_str(), nullptr);
    return run;
}
