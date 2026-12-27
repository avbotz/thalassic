#include "sub_control/reference_generator.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include <Eigen/Dense>

namespace sub_control {

namespace {

// A HOLD latches its position once the reference is this still.
constexpr double STOPPED_VELOCITY = 0.02;      // [m/s] or [rad/s]
constexpr double STOPPED_ACCELERATION = 0.05;  // [m/s^2] or [rad/s^2]
constexpr double UNLIMITED = std::numeric_limits<double>::infinity();

Eigen::Matrix<double, 1, 1> scalar(double value) { return Eigen::Matrix<double, 1, 1>(value); }

bool no_push(const std::array<AxisMode, NUM_DOF>& mode, const Vector6d& effort) {
    return std::ranges::all_of(mode, [](AxisMode m) { return m == AxisMode::EFFORT; }) && effort.isZero(0.0);
}

}  // namespace

bool MotionCommand::asks_for_motion() const {
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        const bool tilt = axis == ROLL || axis == PITCH;
        if ((mode[axis] == AxisMode::POSITION && (!tilt || position[axis] != 0.0)) ||
            (mode[axis] == AxisMode::VELOCITY && velocity[axis] != 0.0) ||
            (mode[axis] == AxisMode::EFFORT && effort[axis] != 0.0)) {
            return true;
        }
    }
    return false;
}

bool MotionCommand::lets_go() const { return no_push(mode, effort); }

bool ReferenceGenerator::limp() const { return no_push(mode_, effort_); }

void ReferenceGenerator::restart(const Vector6d& pose) {
    horizontal_.reset(pose.head<2>());
    vertical_.reset(scalar(pose[Z]));
    for (int axis = ROLL; axis <= YAW; ++axis) {
        // On the turn the targets count from, or one past +-180 degrees would be a full turn away.
        rotation_[axis - ROLL].reset(scalar(continuous_angle(axis, pose[axis])));
    }
}

void ReferenceGenerator::reset(const Vector6d& pose) {
    horizontal_.reset(pose.head<2>());
    vertical_.reset(scalar(pose[Z]));
    for (int i = 0; i < 3; ++i) {
        rotation_[i].reset(scalar(pose[ROLL + i]));
    }
    mode_.fill(AxisMode::POSITION);
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        set_target(axis, axis == ROLL || axis == PITCH ? 0.0 : pose[axis]);
    }
    velocity_target_.setZero();
    expires_.fill(0.0);
    speed_.fill(1.0);
    altitude_ = false;
    surfacing_ = false;
}

void ReferenceGenerator::set_target(int axis, double target) {
    position_target_[axis] = target;
    bounded_target_[axis] = target;
}

double ReferenceGenerator::continuous_angle(int axis, double angle) const {
    const double reference = rotation_[axis - ROLL].position()(0);
    return reference + wrap_angle(angle - reference);
}

std::string ReferenceGenerator::apply(const MotionCommand& command, const Vector6d& pose, double altitude) {
    if (command.mode[X] != command.mode[Y]) {
        return "x and y must share a mode";
    }
    const bool z_position = command.mode[Z] == AxisMode::POSITION;
    if (z_position && command.altitude && !std::isfinite(altitude)) {
        return "altitude hold needs a DVL altitude, and there is none";
    }
    if (z_position && command.altitude && command.position[Z] < 0.0) {
        return "altitude target is below the bottom";
    }
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if ((command.mode[axis] == AxisMode::POSITION && !std::isfinite(command.position[axis])) ||
            (command.mode[axis] == AxisMode::VELOCITY && !std::isfinite(command.velocity[axis])) ||
            (command.mode[axis] == AxisMode::EFFORT && !std::isfinite(command.effort[axis]))) {
            return "non-finite target";
        }
    }
    if (command.mode[PITCH] == AxisMode::POSITION && std::fabs(command.position[PITCH]) > MAX_PITCH) {
        return "pitch is limited to 80 degrees: do flips in roll";
    }

    // Switching z between depth and altitude rebases it onto the new measurement without disturbing its motion.
    if (z_position && command.altitude != altitude_) {
        vertical_.set_position(scalar(command.altitude ? altitude : pose[Z]));
        altitude_ = command.altitude;
    }
    if (command.mode[Z] != AxisMode::KEEP) {
        surfacing_ = command.surfacing;
    }

    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (command.mode[axis] != AxisMode::KEEP) {
            speed_[axis] = command.speed;
        }
        switch (command.mode[axis]) {
            case AxisMode::KEEP:
                break;
            case AxisMode::POSITION:
                mode_[axis] = AxisMode::POSITION;
                set_target(axis,
                           axis >= ROLL ? continuous_angle(axis, command.position[axis]) : command.position[axis]);
                break;
            case AxisMode::VELOCITY:
                mode_[axis] = AxisMode::VELOCITY;
                velocity_target_[axis] = command.velocity[axis];
                expires_[axis] = command.expires;
                break;
            case AxisMode::HOLD:
                start_hold(axis);
                break;
            case AxisMode::EFFORT:
                mode_[axis] = AxisMode::EFFORT;
                effort_[axis] = command.effort[axis];
                expires_[axis] = command.expires;
                break;
        }
    }
    if (command.mode[X] == AxisMode::VELOCITY) {
        velocity_frame_ = command.velocity_frame;
    }
    return "";
}

void ReferenceGenerator::start_hold(int axis) {
    // A held axis decelerates to rest, then holds where it stopped.
    mode_[axis] = AxisMode::HOLD;
    velocity_target_[axis] = 0.0;
    expires_[axis] = 0.0;
}

void ReferenceGenerator::set_passive(int axis, bool passive) { passive_[axis] = passive; }

void ReferenceGenerator::drop_altitude(double depth_z) {
    if (!altitude_) {
        return;
    }
    altitude_ = false;
    vertical_.set_position(scalar(depth_z));
    start_hold(Z);
}

template <int N>
void ReferenceGenerator::advance(KinematicShaper<N>& shaper, int axis, const Eigen::Vector<double, N>& measured,
                                 ShaperLimits limits, double leash, double dt, double low, double high) {
    // Taking over from the vehicle starts where it is now, not where it was last cycle: the first DVL velocity after a
    // gap can move the estimate by decimetres.
    const bool follows = passive_[axis] || mode_[axis] == AxisMode::EFFORT;
    if (std::exchange(followed_[axis], follows) || follows) {
        shaper.reset(measured);
    }
    if (follows) {
        return;
    }
    limits.max_velocity *= speed_[axis];
    if (mode_[axis] == AxisMode::POSITION) {
        bounded_target_.segment<N>(axis) = position_target_.segment<N>(axis).cwiseMax(low).cwiseMin(high);
        shaper.update_position(bounded_target_.segment<N>(axis), limits, dt);
    } else {
        Eigen::Vector<double, N> velocity = velocity_target_.segment<N>(axis);
        double end = UNLIMITED;
        if constexpr (N == 1) {
            end = velocity(0) > 0.0 ? high : velocity(0) < 0.0 ? low : UNLIMITED;
        } else if (mode_[axis] == AxisMode::VELOCITY && velocity_frame_ == VelocityFrame::HEADING) {
            velocity = Eigen::Rotation2Dd(rotation_[YAW - ROLL].position()(0)) * velocity;
        }
        if (std::isfinite(end)) {
            // The same motion as at that velocity, but it stops there.
            limits.max_velocity = std::min(limits.max_velocity, velocity.norm());
            shaper.update_position(Eigen::Vector<double, N>::Constant(end), limits, dt);
        } else {
            shaper.update_velocity(velocity, limits, dt);
        }
        if (mode_[axis] == AxisMode::HOLD && shaper.stopped(STOPPED_VELOCITY, STOPPED_ACCELERATION)) {
            const Eigen::Vector<double, N> stop = shaper.stopping_point(limits);
            for (int i = 0; i < N; ++i) {
                mode_[axis + i] = AxisMode::POSITION;
                set_target(axis + i, stop(i));
            }
        }
    }
    const Eigen::Vector<double, N> ahead = shaper.position() - measured;
    if (ahead.norm() > leash) {
        shaper.set_position(measured + ahead * (leash / ahead.norm()));
    }
}

void ReferenceGenerator::update(double now, double dt, const Vector6d& pose, const ReferenceLimits& limits) {
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        const bool streamed = mode_[axis] == AxisMode::VELOCITY || mode_[axis] == AxisMode::EFFORT;
        if (streamed && expires_[axis] > 0.0 && now > expires_[axis]) {
            start_hold(axis);
        }
    }
    advance<2>(horizontal_, X, pose.head<2>(), limits.horizontal, limits.translation_leash, dt, -UNLIMITED, UNLIMITED);
    advance<1>(vertical_, Z, pose.segment<1>(Z), limits.vertical, limits.translation_leash, dt, -UNLIMITED,
               surfacing_ ? UNLIMITED : limits.z_max);
    const std::array<ShaperLimits, 3> rotation_limits{limits.roll, limits.pitch, limits.yaw};
    for (int i = 0; i < 3; ++i) {
        const int axis = ROLL + i;
        const double bound = axis == PITCH ? MAX_PITCH : UNLIMITED;
        advance<1>(rotation_[i], axis, scalar(continuous_angle(axis, pose[axis])), rotation_limits[i],
                   limits.rotation_leash, dt, -bound, bound);
    }
}

Vector6d ReferenceGenerator::target() const {
    Vector6d target = position();
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (mode_[axis] == AxisMode::POSITION) {
            target[axis] = bounded_target_[axis];
        }
    }
    return target;
}

}  // namespace sub_control
