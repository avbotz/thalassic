#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "sub_control_interfaces/msg/motion_setpoint.hpp"

// MotionSetpoint builders. Frames as in sub_control: positions and yaw in odom (ENU: z up, so underwater is negative;
// yaw CCW-positive), velocities in body FLU. Only camera-optical bearings need converting, at the vision call sites.
// Each command sets only its non-NaN axes and KEEPs the rest; all go on one topic so they arrive in order.

using SetpointMsg = sub_control_interfaces::msg::MotionSetpoint;

// Gives each command a fresh id, which sub_control echoes in control/error, so MissionNode only counts error updates
// about the latest command.
class SetpointPublisher {
   public:
    using SharedPtr = std::shared_ptr<SetpointPublisher>;

    SetpointPublisher(rclcpp::Node &node, const std::string &topic)
        : publisher_(node.create_publisher<SetpointMsg>(topic, 10)),
          // Unique per process, so an echo of a previous run's command can't pass for this run's.
          next_id_(static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) | 1U) {}

    void publish(SetpointMsg msg) {
        msg.id = next_id_.fetch_add(1);
        last_id_.store(msg.id);
        publisher_->publish(msg);
    }

    // 0 if none.
    std::uint64_t lastId() const { return last_id_.load(); }

    bool wait_for_all_acked(std::chrono::nanoseconds timeout) const { return publisher_->wait_for_all_acked(timeout); }

   private:
    rclcpp::Publisher<SetpointMsg>::SharedPtr publisher_;
    std::atomic<std::uint64_t> next_id_;
    std::atomic<std::uint64_t> last_id_{0};
};

// How close control/error must come for a move to count as arrived.
constexpr double POSITION_TOLERANCE = 0.25;    // m
constexpr double ANGLE_TOLERANCE = 0.0872665;  // rad, 5 deg
constexpr double UNSPECIFIED_PORT = std::numeric_limits<double>::quiet_NaN();

// To [-pi, pi]. An infinite angle (bad port or bearing) gives NaN, which the commands below leave alone.
inline double normalizeAngle(const double angle) { return std::remainder(angle, 2.0 * M_PI); }

// How long a move may take before it counts as stuck (current, dead thruster, altitude hold without bottom lock): its
// size at about a third of sub_control's speed limits, plus settle time. Generous but bounded.
inline std::chrono::milliseconds moveTimeout(const double horizontal, const double vertical, const double angle) {
    constexpr double SETTLE_S = 20.0;
    constexpr double HORIZONTAL_SPEED = 0.15;  // m/s
    constexpr double VERTICAL_SPEED = 0.1;     // m/s
    constexpr double YAW_RATE = 0.2;           // rad/s
    const double seconds = SETTLE_S + std::fabs(horizontal) / HORIZONTAL_SPEED + std::fabs(vertical) / VERTICAL_SPEED +
                           std::fabs(angle) / YAW_RATE;
    return std::chrono::milliseconds(static_cast<std::int64_t>(seconds * 1000.0));
}

inline SetpointMsg command(const rclcpp::Clock &clock) {
    SetpointMsg msg;
    msg.header.stamp = clock.now();
    msg.mode.fill(SetpointMsg::KEEP);
    return msg;
}

// The given axes [x, y, z, roll, pitch, yaw] stop and hold where they stop; the rest keep theirs. x and y share a mode,
// so holding either holds both.
inline SetpointMsg holdCommand(const rclcpp::Clock &clock, const std::array<bool, 6> &axes) {
    SetpointMsg msg = command(clock);
    for (std::size_t i = 0; i < axes.size(); ++i) {
        if (axes[i] || (i < 2 && axes[1 - i])) {
            msg.mode[i] = SetpointMsg::HOLD;
        }
    }
    return msg;
}

// x, y, z and yaw stop and hold where they stop; roll and pitch keep holding level.
inline SetpointMsg holdCommand(const rclcpp::Clock &clock) {
    return holdCommand(clock, {true, true, true, false, false, true});
}

// x and y share a mode in sub_control: give both or neither. `altitude` makes z height above the bottom, not odom z.
inline SetpointMsg positionCommand(const rclcpp::Clock &clock, const std::array<double, 3> &target,
                                   const bool altitude) {
    SetpointMsg msg = command(clock);
    for (std::size_t i = 0; i < 3; ++i) {
        if (std::isfinite(target[i])) {
            msg.mode[i] = SetpointMsg::POSITION;
            msg.position[i] = target[i];
        }
    }
    msg.altitude = altitude;
    return msg;
}

// NaN axes are left alone. x and y share a mode, so giving either sets both, the other to zero. Holds until replaced.
inline SetpointMsg linearVelocityCommand(const rclcpp::Clock &clock, const std::array<double, 3> &target) {
    SetpointMsg msg = command(clock);
    msg.velocity_frame = SetpointMsg::HEADING;
    if (std::isfinite(target[0]) || std::isfinite(target[1])) {
        msg.mode[0] = msg.mode[1] = SetpointMsg::VELOCITY;
        msg.velocity[0] = std::isfinite(target[0]) ? target[0] : 0.0;
        msg.velocity[1] = std::isfinite(target[1]) ? target[1] : 0.0;
    }
    if (std::isfinite(target[2])) {
        msg.mode[2] = SetpointMsg::VELOCITY;
        msg.velocity[2] = target[2];
    }
    return msg;
}

inline SetpointMsg attitudeCommand(const rclcpp::Clock &clock, const std::array<double, 3> &target) {
    SetpointMsg msg = command(clock);
    for (std::size_t i = 0; i < 3; ++i) {
        if (std::isfinite(target[i])) {
            msg.mode[3 + i] = SetpointMsg::POSITION;
            msg.position[3 + i] = target[i];
        }
    }
    return msg;
}

// NaN axes are left alone (e.g. stay level while spinning).
inline SetpointMsg angularVelocityCommand(const rclcpp::Clock &clock, const std::array<double, 3> &target) {
    SetpointMsg msg = command(clock);
    for (std::size_t i = 0; i < 3; ++i) {
        if (std::isfinite(target[i])) {
            msg.mode[3 + i] = SetpointMsg::VELOCITY;
            msg.velocity[3 + i] = target[i];
        }
    }
    return msg;
}
