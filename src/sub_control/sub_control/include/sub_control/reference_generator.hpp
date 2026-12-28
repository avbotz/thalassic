#pragma once

#include "sub_control/axes.hpp"
#include "sub_control/controller.hpp"
#include "sub_control/trajectory.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <string>

namespace sub_control {

enum class AxisMode : std::uint8_t { KEEP = 0, POSITION = 1, VELOCITY = 2, HOLD = 3, EFFORT = 4 };
enum class VelocityFrame : std::uint8_t { HEADING = 0, WORLD = 1 };

struct MotionCommand {
    std::array<AxisMode, NUM_DOF> mode{};
    Vector6d position{Vector6d::Zero()};
    Vector6d velocity{Vector6d::Zero()};
    Vector6d effort{Vector6d::Zero()};
    VelocityFrame velocity_frame{VelocityFrame::HEADING};
    bool altitude{false};
    bool surfacing{false};
    double expires{0.0};  // [s]
    double speed{1.0};

    // Holding, levelling and standing still are no reason to start the thrusters.
    bool asks_for_motion() const;
    bool lets_go() const;
};

struct ReferenceLimits {
    ShaperLimits horizontal{0.5, 0.25, 0.5};
    ShaperLimits vertical{0.3, 0.2, 0.4};
    ShaperLimits roll{0.5, 1.0, 2.0};
    ShaperLimits pitch{0.5, 1.0, 2.0};
    ShaperLimits yaw{0.6, 0.8, 2.0};
    double z_max{std::numeric_limits<double>::infinity()};
};

// x and y in odom, z as depth or DVL altitude, and ZYX Euler angles that stay unwrapped.
class ReferenceGenerator {
   public:
    void reset(const Vector6d& pose);
    void restart(const Vector6d& pose);

    // Returns why it was rejected, or nothing.
    std::string apply(const MotionCommand& command, const Vector6d& pose, double altitude);

    // `pose` has the altitude for its z while altitude().
    void update(double now, double dt, const Vector6d& pose, const ReferenceLimits& limits);

    void set_passive(int axis, bool passive) { passive_[axis] = passive; }
    void drop_altitude(double depth_z);

    AxisMode mode(int axis) const { return mode_[axis]; }
    bool altitude() const { return altitude_; }
    bool surfacing() const { return surfacing_; }
    bool limp() const;

    Vector6d target() const;
    double effort(int axis) const { return effort_[axis]; }
    ControlReference reference() const;

   private:
    void hold(int axis);
    void set_target(int axis, double target);
    double continuous_angle(int axis, double angle) const;
    void expire(double now);

    struct Span {
        double low, high;
    };
    template <int N>
    void advance(KinematicShaper<N>& shaper, int axis, const Eigen::Vector<double, N>& measured, ShaperLimits limits,
                 double leash, double dt, const Span& span);
    template <int N>
    void advance_velocity(KinematicShaper<N>& shaper, int axis, ShaperLimits limits, double dt, const Span& span);
    template <int N>
    void latch_hold(const KinematicShaper<N>& shaper, int axis, const ShaperLimits& limits);

    std::array<AxisMode, NUM_DOF> mode_{AxisMode::HOLD, AxisMode::HOLD, AxisMode::HOLD,
                                        AxisMode::HOLD, AxisMode::HOLD, AxisMode::HOLD};
    AxisFlags passive_{};
    AxisFlags followed_{};
    Vector6d position_target_{Vector6d::Zero()};
    Vector6d bounded_target_{Vector6d::Zero()};
    Vector6d velocity_target_{Vector6d::Zero()};
    Vector6d effort_{Vector6d::Zero()};
    VelocityFrame velocity_frame_{VelocityFrame::HEADING};
    std::array<double, NUM_DOF> expires_{};
    std::array<double, NUM_DOF> speed_{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    bool altitude_{false};
    bool surfacing_{false};

    KinematicShaper<2> horizontal_;
    KinematicShaper<1> vertical_;
    std::array<KinematicShaper<1>, 3> rotation_;
};

}
