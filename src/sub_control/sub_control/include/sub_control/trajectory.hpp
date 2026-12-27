#ifndef SUB_CONTROL_TRAJECTORY_HPP_
#define SUB_CONTROL_TRAJECTORY_HPP_

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace sub_control {

// Online jerk-limited shaping of a target that may jump (every frame, when visual servoing) into a smooth position,
// velocity and acceleration reference. ArduPilot's laws (AP_Math/control.cpp): a square-root position controller
// braking at half the acceleration limit, then a jerk-limited acceleration slew. Unlike ArduPilot (damping 0.7,
// overshoots), the position gain is a quarter of the velocity gain, so the approach is critically damped.

struct ShaperLimits {
    double max_velocity{0.5};
    double max_acceleration{0.25};
    double max_jerk{0.5};
};

// Limits apply to the vector's length, so a diagonal move is a straight line.
template <int N>
class KinematicShaper {
   public:
    using Vector = Eigen::Matrix<double, N, 1>;

    void reset(const Vector& position) {
        position_ = position;
        velocity_.setZero();
        acceleration_.setZero();
    }

    // Advance by dt toward `target`, arriving at rest.
    void update_position(const Vector& target, const ShaperLimits& limits, double dt) {
        Vector velocity = scaled_sqrt(target - position_, position_gain(limits), 0.5 * limits.max_acceleration, dt);
        limit_length(velocity, limits.max_velocity);
        shape_velocity(velocity, limits, dt);
    }

    // Where update_position() would command the current velocity: a hold latched here neither brakes nor pulls back.
    Vector stopping_point(const ShaperLimits& limits) const { return position_ + velocity_ / position_gain(limits); }

    // Advance by dt toward moving at `target` (position keeps integrating).
    void update_velocity(Vector target, const ShaperLimits& limits, double dt) {
        limit_length(target, limits.max_velocity);
        shape_velocity(target, limits, dt);
    }

    // Moves the reference without disturbing its motion (leash, or rebase after an estimate jump).
    void set_position(const Vector& position) { position_ = position; }

    bool stopped(double velocity_tolerance, double acceleration_tolerance) const {
        return velocity_.norm() <= velocity_tolerance && acceleration_.norm() <= acceleration_tolerance;
    }

    const Vector& position() const { return position_; }
    const Vector& velocity() const { return velocity_; }
    const Vector& acceleration() const { return acceleration_; }

   private:
    static double velocity_gain(const ShaperLimits& limits) { return limits.max_jerk / limits.max_acceleration; }
    static double position_gain(const ShaperLimits& limits) { return 0.25 * velocity_gain(limits); }

    static void limit_length(Vector& v, double max_length) {
        const double length = v.norm();
        if (!(length <= max_length)) {
            v *= max_length / length;
        }
    }

    // Velocity closing `error` braking at `accel`: linear (gain p) near zero, square-root (constant deceleration)
    // farther out, never more than closes it in one dt, so it cannot chatter about zero.
    static Vector scaled_sqrt(const Vector& error, double p, double accel, double dt) {
        const double length = error.norm();
        if (length <= 0.0) {
            return Vector::Zero();
        }
        const double linear = accel / (p * p);
        const double speed = length > linear ? std::sqrt(2.0 * accel * (length - linear / 2.0)) : length * p;
        return error * (std::min(speed, length / dt) / length);
    }

    void shape_velocity(const Vector& velocity_target, const ShaperLimits& limits, double dt) {
        Vector accel_target = scaled_sqrt(velocity_target - velocity_, velocity_gain(limits), limits.max_jerk, dt);
        limit_length(accel_target, limits.max_acceleration);

        Vector delta = accel_target - acceleration_;
        limit_length(delta, limits.max_jerk * dt);
        acceleration_ += delta;

        position_ += velocity_ * dt + 0.5 * acceleration_ * dt * dt;
        velocity_ += acceleration_ * dt;
    }

    Vector position_{Vector::Zero()};
    Vector velocity_{Vector::Zero()};
    Vector acceleration_{Vector::Zero()};
};

}  // namespace sub_control

#endif  // SUB_CONTROL_TRAJECTORY_HPP_
