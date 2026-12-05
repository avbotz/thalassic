#ifndef SUB_CONTROL_REFERENCE_GENERATOR_HPP_
#define SUB_CONTROL_REFERENCE_GENERATOR_HPP_

#include "sub_control/trajectory.hpp"
#include "sub_control/utils.hpp"

#include <array>
#include <cstdint>
#include <string>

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
    double expires{0.0};  // [s] clock time after which VELOCITY and EFFORT axes HOLD; 0 never
};

struct ReferenceLimits {
    ShaperLimits horizontal{0.5, 0.25, 0.5};
    ShaperLimits vertical{0.3, 0.2, 0.4};
    ShaperLimits roll{0.5, 1.0, 2.0};
    ShaperLimits pitch{0.5, 1.0, 2.0};
    ShaperLimits yaw{0.6, 0.8, 2.0};
    double translation_leash{0.5};  // [m] the reference stays this close to the vehicle
    double rotation_leash{0.5};     // [rad]
};

// Shapes each axis's target into a smooth reference. Translation is odom ENU (x/y together, so moves are straight);
// z is depth or DVL altitude; rotations are ZYX Euler angles kept unwrapped so turns take the short way, no jumps.
class ReferenceGenerator {
   public:
    // Holds `pose` ([x, y, z, roll, pitch, yaw], z as depth), except roll and pitch, which level out.
    void reset(const Vector6d& pose);

    // `altitude` is the measured DVL altitude (NaN if unknown). Returns why it was rejected, or "" if applied.
    std::string apply(const MotionCommand& command, const Vector6d& pose, double altitude);

    // `pose` has z in the coordinates altitude() says.
    void update(double now, double dt, const Vector6d& pose, const ReferenceLimits& limits);

    // Passive axes (no feedback) follow the measured pose but keep mode and target, so they resume from wherever
    // the vehicle is. EFFORT axes always do.
    void set_passive(int axis, bool passive);

    // z holds its current depth instead.
    void drop_altitude(double depth_z);

    AxisMode mode(int axis) const { return mode_[axis]; }
    bool altitude() const { return altitude_; }
    VelocityFrame velocity_frame() const { return velocity_frame_; }

    // POSITION target, or else the reference.
    Vector6d target() const;
    // In its command frame, or 0.
    double velocity_target(int axis) const { return mode_[axis] == AxisMode::VELOCITY ? velocity_target_[axis] : 0.0; }
    // Body [N] or [N m], or 0.
    double effort(int axis) const { return mode_[axis] == AxisMode::EFFORT ? effort_[axis] : 0.0; }

    Vector6d position() const;
    Vector6d velocity() const;
    Vector6d acceleration() const;

   private:
    void start_hold(int axis);
    double continuous_angle(int axis, double angle) const;

    std::array<AxisMode, NUM_DOF> mode_{AxisMode::HOLD, AxisMode::HOLD, AxisMode::HOLD,
                                        AxisMode::HOLD, AxisMode::HOLD, AxisMode::HOLD};
    std::array<bool, NUM_DOF> passive_{};
    Vector6d position_target_{Vector6d::Zero()};
    Vector6d velocity_target_{Vector6d::Zero()};
    Vector6d effort_{Vector6d::Zero()};
    VelocityFrame velocity_frame_{VelocityFrame::HEADING};
    std::array<double, NUM_DOF> expires_{};  // [s] per VELOCITY or EFFORT axis, 0 never
    bool altitude_{false};

    KinematicShaper<2> horizontal_;
    KinematicShaper<1> vertical_;
    std::array<KinematicShaper<1>, 3> rotation_;
};

#endif  // SUB_CONTROL_REFERENCE_GENERATOR_HPP_
