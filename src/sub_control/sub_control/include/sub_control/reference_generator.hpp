#ifndef SUB_CONTROL_REFERENCE_GENERATOR_HPP_
#define SUB_CONTROL_REFERENCE_GENERATOR_HPP_

#include "sub_control/trajectory.hpp"
#include "sub_control/utils.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <string>

namespace sub_control {

// Values match sub_control_interfaces/MotionSetpoint.
enum class AxisMode : std::uint8_t { KEEP = 0, POSITION = 1, VELOCITY = 2, HOLD = 3, EFFORT = 4 };
enum class VelocityFrame : std::uint8_t { HEADING = 0, WORLD = 1 };

// Decoded MotionSetpoint; rotations are ZYX Euler angles and their rates.
struct MotionCommand {
    std::array<AxisMode, NUM_DOF> mode{};
    Vector6d position{Vector6d::Zero()};
    Vector6d velocity{Vector6d::Zero()};
    Vector6d effort{Vector6d::Zero()};
    VelocityFrame velocity_frame{VelocityFrame::HEADING};
    bool altitude{false};
    bool surfacing{false};  // z may go above ReferenceLimits::z_max
    double expires{0.0};    // [s] clock time after which VELOCITY and EFFORT axes HOLD; 0 never
    double speed{1.0};      // fraction of the velocity limits, for the axes this commands

    // Whether it asks the vehicle to go anywhere, or to push. Holding, levelling and standing still are what it does
    // anyway, and no reason to start the thrusters of one that has just been released.
    bool asks_for_motion() const;
    // Whether it leaves every axis to the water: an EFFORT of 0 on each.
    bool lets_go() const;
};

// Euler angles flip at 90 degrees of pitch. A flip is done in roll, which has no such limit.
inline constexpr double MAX_PITCH = 1.4;  // [rad]

struct ReferenceLimits {
    ShaperLimits horizontal{0.5, 0.25, 0.5};
    ShaperLimits vertical{0.3, 0.2, 0.4};
    ShaperLimits roll{0.5, 1.0, 2.0};
    ShaperLimits pitch{0.5, 1.0, 2.0};
    ShaperLimits yaw{0.6, 0.8, 2.0};
    double translation_leash{0.5};  // [m] the reference stays this close to the vehicle
    double rotation_leash{0.5};     // [rad]
    // [m] As far up as z goes, in the coordinates it is tracked in, unless surfacing.
    double z_max{std::numeric_limits<double>::infinity()};
};

// Shapes each axis's target into a smooth reference. Translation is odom ENU (x/y together, so moves are straight);
// z is depth or DVL altitude; rotations are ZYX Euler angles kept unwrapped so turns take the short way, no jumps.
class ReferenceGenerator {
   public:
    // Holds `pose` ([x, y, z, roll, pitch, yaw], z as depth), except roll and pitch, which level out.
    void reset(const Vector6d& pose);
    // Starts again from `pose` at rest, towards the same targets.
    void restart(const Vector6d& pose);

    // `altitude` is the measured DVL altitude (NaN if unknown). Returns why it was rejected, or "" if applied.
    std::string apply(const MotionCommand& command, const Vector6d& pose, double altitude);

    // `pose` has z in the coordinates altitude() says.
    void update(double now, double dt, const Vector6d& pose, const ReferenceLimits& limits);

    // Passive axes follow the measured pose but keep mode and target, so they resume from wherever the vehicle is.
    // EFFORT axes always do.
    void set_passive(int axis, bool passive);

    // z holds its current depth instead.
    void drop_altitude(double depth_z);

    AxisMode mode(int axis) const { return mode_[axis]; }
    bool altitude() const { return altitude_; }
    bool surfacing() const { return surfacing_; }

    // POSITION target, within the limits, or else the reference.
    Vector6d target() const;
    // Body [N] or [N m], or 0.
    double effort(int axis) const { return mode_[axis] == AxisMode::EFFORT ? effort_[axis] : 0.0; }
    // Whether every axis is left to the water, by one command or by several.
    bool limp() const;

    Vector6d position() const {
        return collect([](const auto& shaper) { return shaper.position(); });
    }
    Vector6d velocity() const {
        return collect([](const auto& shaper) { return shaper.velocity(); });
    }
    Vector6d acceleration() const {
        return collect([](const auto& shaper) { return shaper.acceleration(); });
    }

   private:
    void start_hold(int axis);
    void set_target(int axis, double target);
    double continuous_angle(int axis, double angle) const;
    // One shaper by dt: x and y together (N = 2), or a single axis kept within [low, high].
    template <int N>
    void advance(KinematicShaper<N>& shaper, int axis, const Eigen::Vector<double, N>& measured, ShaperLimits limits,
                 double leash, double dt, double low, double high);
    Vector6d collect(auto get) const {
        Vector6d v;
        v << get(horizontal_), get(vertical_), get(rotation_[0]), get(rotation_[1]), get(rotation_[2]);
        return v;
    }

    std::array<AxisMode, NUM_DOF> mode_{AxisMode::HOLD, AxisMode::HOLD, AxisMode::HOLD,
                                        AxisMode::HOLD, AxisMode::HOLD, AxisMode::HOLD};
    std::array<bool, NUM_DOF> passive_{};
    std::array<bool, NUM_DOF> followed_{};  // the reference was the measured pose last cycle
    Vector6d position_target_{Vector6d::Zero()};
    Vector6d bounded_target_{Vector6d::Zero()};  // position_target_ within the limits of the last update()
    Vector6d velocity_target_{Vector6d::Zero()};
    Vector6d effort_{Vector6d::Zero()};
    VelocityFrame velocity_frame_{VelocityFrame::HEADING};
    std::array<double, NUM_DOF> expires_{};  // [s] per VELOCITY or EFFORT axis, 0 never
    std::array<double, NUM_DOF> speed_{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    bool altitude_{false};
    bool surfacing_{false};

    KinematicShaper<2> horizontal_;
    KinematicShaper<1> vertical_;
    std::array<KinematicShaper<1>, 3> rotation_;
};

}  // namespace sub_control

#endif  // SUB_CONTROL_REFERENCE_GENERATOR_HPP_
