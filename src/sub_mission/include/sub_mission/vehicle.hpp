#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sub_control_interfaces/msg/error.hpp"
#include "sub_control_interfaces/msg/motion_setpoint.hpp"

// MotionSetpoint's axes. Positions and attitudes in odom (ENU: z up, so 1 m deep is -1; yaw counter-clockwise),
// velocities in body FLU along the heading.
enum Axis : std::size_t { X, Y, Z, ROLL, PITCH, YAW };
using Pose = std::array<double, 6>;
using Axes = std::array<bool, 6>;

constexpr double UNSET = std::numeric_limits<double>::quiet_NaN();
constexpr Pose UNSET_POSE = {UNSET, UNSET, UNSET, UNSET, UNSET, UNSET};

// How close control/error must come for a move to count as arrived.
constexpr double POSITION_TOLERANCE = 0.25;    // m
constexpr double ANGLE_TOLERANCE = 0.0872665;  // rad, 5 deg

// To [-pi, pi]; NaN for an infinite angle.
inline double normalizeAngle(const double angle) { return std::remainder(angle, 2.0 * M_PI); }

// How long a move may take before it counts as stuck: its size at about a third of sub_control's speed limits, plus
// settle time.
std::chrono::milliseconds moveTimeout(double horizontal, double vertical, double angle);

// The mission's only way to command sub_control, and its view of the vehicle. It remembers the targets it sent, so
// relative moves add to them rather than to wherever the vehicle has drifted. Not thread-safe: MissionNode locks it.
class Vehicle {
   public:
    using SetpointMsg = sub_control_interfaces::msg::MotionSetpoint;
    using ErrorMsg = sub_control_interfaces::msg::Error;

    // sub_control holds a streamed velocity not resent within this long, so a stalled mission cannot drive away.
    static constexpr double STREAM_TIMEOUT = 1.0;  // s

    explicit Vehicle(rclcpp::Node &node);

    // Each command sends one MotionSetpoint, changing only the axes it names, and returns its id for progress().
    // Targets on the finite axes; z is height above the bottom if `altitude`. x and y share a mode: giving one keeps
    // the other at its target.
    std::uint64_t moveTo(const Pose &target, bool altitude = false);
    // Velocities on the finite axes, held until STREAM_TIMEOUT: resend to keep going. x and y share a mode: giving
    // one sets the other to zero.
    std::uint64_t drive(const Pose &velocity);
    // The axes brake and hold where they come to rest.
    std::uint64_t hold(const Axes &axes);
    // x, y, z and yaw hold; roll and pitch stay level.
    std::uint64_t stop();

    enum class Progress { MOVING, ARRIVED, REJECTED };
    // Whether sub_control took up command `id` and has brought `axes` within tolerance.
    Progress progress(std::uint64_t id, const Axes &axes) const;

    // An axis's target, or its measured value if it holds none (moving at a velocity, or unset since the release).
    double target(std::size_t axis) const;
    bool altitudeHeld() const { return altitude; }
    const Pose &measured() const { return pose; }

    void onOdometry(const nav_msgs::msg::Odometry &msg);
    void onError(const ErrorMsg &msg);
    // sub_control re-zeroes the pose and holds where it is at a kill-switch release, so no target still stands.
    void onRelease();

    // Wait for sub_control to receive what was sent before the process exits.
    void flush();

    // Public for tests.
    Pose pose{};
    Pose targets = UNSET_POSE;
    bool altitude = false;
    std::optional<ErrorMsg> error;
    SetpointMsg last_sent;

   private:
    std::uint64_t send(SetpointMsg msg);
    SetpointMsg command() const;

    rclcpp::Clock::SharedPtr clock;
    rclcpp::Logger logger;
    rclcpp::Publisher<SetpointMsg>::SharedPtr publisher;
    // Unique per process and increasing, so an echo of an earlier run's command can't pass for this run's.
    std::uint64_t next_id;
    std::uint64_t reported_rejection = 0;
};
