#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace sub_control {

struct ShaperLimits {
    double max_velocity{0.5};
    double max_acceleration{0.25};
    double max_jerk{0.5};
};

// After ArduPilot's AP_Math/control.cpp. Limits are for the vector's length: a diagonal move is a straight line.
template <int N>
class KinematicShaper {
   public:
    using Vector = Eigen::Matrix<double, N, 1>;

    void reset(const Vector& position) {
        position_ = position;
        velocity_.setZero();
        acceleration_.setZero();
    }

    void update_position(const Vector& target, const ShaperLimits& limits, double dt) {
        Vector velocity = scaled_sqrt(target - position_, position_gain(limits), 0.5 * limits.max_acceleration, dt);
        limit_length(velocity, limits.max_velocity);
        shape_velocity(velocity, limits, dt);
    }

    void update_velocity(Vector target, const ShaperLimits& limits, double dt) {
        limit_length(target, limits.max_velocity);
        shape_velocity(target, limits, dt);
    }

    Vector stopping_point(const ShaperLimits& limits) const { return position_ + velocity_ / position_gain(limits); }

    void move_to(const Vector& position) { position_ = position; }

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

    // Never closes more than `error` in one dt, so that it does not chatter about zero.
    static Vector scaled_sqrt(const Vector& error, double gain, double deceleration, double dt) {
        const double length = error.norm();
        if (length <= 0.0) {
            return Vector::Zero();
        }
        const double nearby = deceleration / (gain * gain);
        const double speed = length > nearby ? std::sqrt(2.0 * deceleration * (length - nearby / 2.0)) : length * gain;
        return error * (std::min(speed, length / dt) / length);
    }

    void shape_velocity(const Vector& target, const ShaperLimits& limits, double dt) {
        Vector acceleration = scaled_sqrt(target - velocity_, velocity_gain(limits), limits.max_jerk, dt);
        limit_length(acceleration, limits.max_acceleration);
        Vector change = acceleration - acceleration_;
        limit_length(change, limits.max_jerk * dt);
        acceleration_ += change;
        position_ += velocity_ * dt + 0.5 * acceleration_ * dt * dt;
        velocity_ += acceleration_ * dt;
    }

    Vector position_{Vector::Zero()};
    Vector velocity_{Vector::Zero()};
    Vector acceleration_{Vector::Zero()};
};

}
