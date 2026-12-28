#include "sub_control/reference_generator.hpp"

#include "sub_control/rotations.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include <Eigen/Dense>

namespace sub_control {

namespace {

constexpr double UNLIMITED = std::numeric_limits<double>::infinity();
constexpr double MAX_PITCH = 1.4;  // [rad], as ZYX Euler angles flip at 90 degrees
// The reference never gets further from the vehicle.
constexpr double TRANSLATION_LEASH = 0.5;  // [m]
constexpr double ROTATION_LEASH = 0.5;     // [rad]
// A HOLD keeps its place once the reference is this still.
constexpr double STOPPED_VELOCITY = 0.02;      // [m/s]
constexpr double STOPPED_ACCELERATION = 0.05;  // [m/s^2]

Eigen::Matrix<double, 1, 1> scalar(double value) { return Eigen::Matrix<double, 1, 1>(value); }

bool leaves_all_to_the_water(const std::array<AxisMode, NUM_DOF>& mode, const Vector6d& effort) {
    return std::ranges::all_of(mode, [](AxisMode m) { return m == AxisMode::EFFORT; }) && effort.isZero(0.0);
}

bool has_finite_targets(const MotionCommand& command) {
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if ((command.mode[axis] == AxisMode::POSITION && !std::isfinite(command.position[axis])) ||
            (command.mode[axis] == AxisMode::VELOCITY && !std::isfinite(command.velocity[axis])) ||
            (command.mode[axis] == AxisMode::EFFORT && !std::isfinite(command.effort[axis]))) {
            return false;
        }
    }
    return true;
}

std::string why_impossible(const MotionCommand& command, double altitude) {
    const bool to_altitude = command.mode[Z] == AxisMode::POSITION && command.altitude;
    if (command.mode[X] != command.mode[Y]) {
        return "x and y must share a mode";
    }
    if (to_altitude && !std::isfinite(altitude)) {
        return "altitude hold needs a DVL altitude, and there is none";
    }
    if (to_altitude && command.position[Z] < 0.0) {
        return "altitude target is below the bottom";
    }
    if (!has_finite_targets(command)) {
        return "non-finite target";
    }
    if (command.mode[PITCH] == AxisMode::POSITION && std::fabs(command.position[PITCH]) > MAX_PITCH) {
        return "pitch is limited to 80 degrees: do flips in roll";
    }
    return "";
}

}

bool MotionCommand::asks_for_motion() const {
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        const bool levels = (axis == ROLL || axis == PITCH) && position[axis] == 0.0;
        if ((mode[axis] == AxisMode::POSITION && !levels) ||
            (mode[axis] == AxisMode::VELOCITY && velocity[axis] != 0.0) ||
            (mode[axis] == AxisMode::EFFORT && effort[axis] != 0.0)) {
            return true;
        }
    }
    return false;
}

bool MotionCommand::lets_go() const { return leaves_all_to_the_water(mode, effort); }

bool ReferenceGenerator::limp() const { return leaves_all_to_the_water(mode_, effort_); }

void ReferenceGenerator::restart(const Vector6d& pose) {
    horizontal_.reset(pose.head<2>());
    vertical_.reset(scalar(pose[Z]));
    for (int axis = ROLL; axis <= YAW; ++axis) {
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
    if (std::string why = why_impossible(command, altitude); !why.empty()) {
        return why;
    }
    if (command.mode[Z] == AxisMode::POSITION && command.altitude != altitude_) {
        vertical_.move_to(scalar(command.altitude ? altitude : pose[Z]));
        altitude_ = command.altitude;
    }
    if (command.mode[Z] != AxisMode::KEEP) {
        surfacing_ = command.surfacing;
    }
    if (command.mode[X] == AxisMode::VELOCITY) {
        velocity_frame_ = command.velocity_frame;
    }
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (command.mode[axis] == AxisMode::KEEP) {
            continue;
        }
        mode_[axis] = command.mode[axis];
        speed_[axis] = command.speed;
        switch (command.mode[axis]) {
            case AxisMode::KEEP:
                break;
            case AxisMode::POSITION:
                set_target(axis,
                           axis >= ROLL ? continuous_angle(axis, command.position[axis]) : command.position[axis]);
                break;
            case AxisMode::VELOCITY:
                velocity_target_[axis] = command.velocity[axis];
                expires_[axis] = command.expires;
                break;
            case AxisMode::HOLD:
                hold(axis);
                break;
            case AxisMode::EFFORT:
                effort_[axis] = command.effort[axis];
                expires_[axis] = command.expires;
                break;
        }
    }
    return "";
}

void ReferenceGenerator::hold(int axis) {
    mode_[axis] = AxisMode::HOLD;
    velocity_target_[axis] = 0.0;
    expires_[axis] = 0.0;
}

void ReferenceGenerator::drop_altitude(double depth_z) {
    altitude_ = false;
    vertical_.move_to(scalar(depth_z));
    hold(Z);
}

void ReferenceGenerator::expire(double now) {
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        const bool streamed = mode_[axis] == AxisMode::VELOCITY || mode_[axis] == AxisMode::EFFORT;
        if (streamed && expires_[axis] > 0.0 && now > expires_[axis]) {
            hold(axis);
        }
    }
}

void ReferenceGenerator::update(double now, double dt, const Vector6d& pose, const ReferenceLimits& limits) {
    expire(now);
    advance<2>(horizontal_, X, pose.head<2>(), limits.horizontal, TRANSLATION_LEASH, dt, {-UNLIMITED, UNLIMITED});
    advance<1>(vertical_, Z, pose.segment<1>(Z), limits.vertical, TRANSLATION_LEASH, dt,
               {-UNLIMITED, surfacing_ ? UNLIMITED : limits.z_max});
    for (const auto& [axis, rotation_limits] :
         {std::pair{ROLL, limits.roll}, {PITCH, limits.pitch}, {YAW, limits.yaw}}) {
        const double most = axis == PITCH ? MAX_PITCH : UNLIMITED;
        advance<1>(rotation_[axis - ROLL], axis, scalar(continuous_angle(axis, pose[axis])), rotation_limits,
                   ROTATION_LEASH, dt, {-most, most});
    }
}

template <int N>
void ReferenceGenerator::advance(KinematicShaper<N>& shaper, int axis, const Eigen::Vector<double, N>& measured,
                                 ShaperLimits limits, double leash, double dt, const Span& span) {
    const bool follows = passive_[axis] || mode_[axis] == AxisMode::EFFORT;
    if (std::exchange(followed_[axis], follows) || follows) {
        shaper.reset(measured);
    }
    if (follows) {
        return;
    }
    limits.max_velocity *= speed_[axis];
    if (mode_[axis] == AxisMode::POSITION) {
        bounded_target_.segment<N>(axis) = position_target_.segment<N>(axis).cwiseMax(span.low).cwiseMin(span.high);
        shaper.update_position(bounded_target_.segment<N>(axis), limits, dt);
    } else {
        advance_velocity(shaper, axis, limits, dt, span);
    }
    const Eigen::Vector<double, N> ahead = shaper.position() - measured;
    if (ahead.norm() > leash) {
        shaper.move_to(measured + ahead * (leash / ahead.norm()));
    }
}

template <int N>
void ReferenceGenerator::advance_velocity(KinematicShaper<N>& shaper, int axis, ShaperLimits limits, double dt,
                                          const Span& span) {
    Eigen::Vector<double, N> velocity = velocity_target_.segment<N>(axis);
    double end = UNLIMITED;
    if constexpr (N == 1) {
        end = velocity(0) > 0.0 ? span.high : velocity(0) < 0.0 ? span.low : UNLIMITED;
    } else if (mode_[axis] == AxisMode::VELOCITY && velocity_frame_ == VelocityFrame::HEADING) {
        velocity = Eigen::Rotation2Dd(rotation_[YAW - ROLL].position()(0)) * velocity;
    }
    if (std::isfinite(end)) {
        limits.max_velocity = std::min(limits.max_velocity, velocity.norm());
        shaper.update_position(Eigen::Vector<double, N>::Constant(end), limits, dt);
    } else {
        shaper.update_velocity(velocity, limits, dt);
    }
    if (mode_[axis] == AxisMode::HOLD && shaper.stopped(STOPPED_VELOCITY, STOPPED_ACCELERATION)) {
        latch_hold(shaper, axis, limits);
    }
}

template <int N>
void ReferenceGenerator::latch_hold(const KinematicShaper<N>& shaper, int axis, const ShaperLimits& limits) {
    const Eigen::Vector<double, N> stop = shaper.stopping_point(limits);
    for (int i = 0; i < N; ++i) {
        mode_[axis + i] = AxisMode::POSITION;
        set_target(axis + i, stop(i));
    }
}

Vector6d ReferenceGenerator::target() const {
    Vector6d target = reference().position;
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (mode_[axis] == AxisMode::POSITION) {
            target[axis] = bounded_target_[axis];
        }
    }
    return target;
}

ControlReference ReferenceGenerator::reference() const {
    const auto collect = [this](auto get) {
        Vector6d all;
        all << get(horizontal_), get(vertical_), get(rotation_[0]), get(rotation_[1]), get(rotation_[2]);
        return all;
    };
    return {collect([](const auto& shaper) { return shaper.position(); }),
            collect([](const auto& shaper) { return shaper.velocity(); }),
            collect([](const auto& shaper) { return shaper.acceleration(); })};
}

}
