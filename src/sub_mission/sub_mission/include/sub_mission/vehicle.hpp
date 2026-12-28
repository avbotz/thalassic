#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sub_control_interfaces/msg/error.hpp"
#include "sub_control_interfaces/msg/motion_setpoint.hpp"
#include "sub_mission/mission_clock.hpp"
#include "sub_mission/route.hpp"

namespace sub_mission {

// MotionSetpoint's axes: positions and attitudes in odom (ENU: 1 m deep is -1), velocities in FLU along the heading.
enum Axis : std::size_t { X, Y, Z, ROLL, PITCH, YAW };
using Pose = std::array<double, 6>;
using Axes = std::array<bool, 6>;

constexpr double UNSET = std::numeric_limits<double>::quiet_NaN();
constexpr Pose UNSET_POSE = {UNSET, UNSET, UNSET, UNSET, UNSET, UNSET};
constexpr Axes ALL_AXES = {true, true, true, true, true, true};
constexpr Axes HORIZONTAL = {true, true, false, false, false, false};

constexpr double POSITION_TOLERANCE = 0.25;    // [m]
constexpr double ANGLE_TOLERANCE = 0.0872665;  // [rad]

// [-pi, pi]; NaN for an infinite angle.
inline double normalize_angle(const double angle) { return std::remainder(angle, 2.0 * M_PI); }

// From the upright frame at `origin`: its yaw turns x and y, all else adds.
Pose out_of(const Pose& origin, const Pose& local);
Pose into(const Pose& origin, const Pose& pose);

std::chrono::milliseconds move_timeout(double horizontal, double vertical, double angle);

// All in the run's first frame, so that targets outlast an odom that is zeroed again.
// Relative moves add to the last target, not to where the vehicle has drifted.
class Vehicle {
   public:
    using SetpointMsg = sub_control_interfaces::msg::MotionSetpoint;
    using ErrorMsg = sub_control_interfaces::msg::Error;

    // A velocity not resent within this ends, so that a stalled mission cannot drive away.
    static constexpr double STREAM_TIMEOUT = 1.0;  // [s]

    explicit Vehicle(rclcpp::Node& node);

    // NaN axes keep their targets, but x and y share a mode: giving one holds the other.
    // `speed` is a share of sub_control's limits.
    std::uint64_t move_to(const Pose& target, double speed = 1.0);
    // The next command that names x or y dives again.
    std::uint64_t rise(double z, double speed);
    // A push: a target out of reach would take all the thrust, with none left to steer.
    std::uint64_t stay_up();
    std::uint64_t go_limp();
    // [rad/s] to the left, until STREAM_TIMEOUT: resend to keep going.
    std::uint64_t turn(double rate);
    std::uint64_t hold(const Axes& axes);
    // After sub_control let go of the targets: a pose reset, its own crash.
    void resend();
    // Not even a stop is sent any more: the vehicle is the next run's.
    void fall_silent() { silent_ = true; }
    void flush();

    bool is_connected() const { return publisher_->get_subscription_count() > 1; }
    bool is_controlled() const;
    bool is_answered() const { return error_ && error_->command_id >= last_sent_.id; }
    bool is_unanswered() const;
    bool is_last(std::uint64_t command_id) const { return last_sent_.id != 0 && command_id == last_sent_.id; }
    bool is_own_command(const rclcpp::MessageInfo& info) const {
        return *publisher_ == info.get_rmw_message_info().publisher_gid;
    }

    enum class Progress {
        PENDING,
        MOVING,
        ARRIVED,
        REJECTED,
        LOST,
    };
    // An axis that nothing measures never arrives, unless `dead_reckoned`.
    Progress progress(std::uint64_t id, const Axes& axes, double position = POSITION_TOLERANCE,
                      double angle = ANGLE_TOLERANCE, bool dead_reckoned = false) const;
    // [m] over the position axes together, and [rad] of the largest angle.
    double distance(const Axes& axes) const;
    double angle(const Axes& axes) const;
    bool measures(const Axes& axes) const;

    const Pose& measured() const { return pose_; }
    Point place() const { return {pose_[X], pose_[Y]}; }
    bool is_still() const;
    double target(std::size_t axis) const;
    double lowest_z() const { return std::min(pose_[Z], target(Z)); }
    double ceiling() const { return ceiling_; }
    bool is_surfacing() const { return targets_[Z] > ceiling_; }
    bool is_limp() const { return limp_; }
    // [rad] since the run began, positive to the left.
    double turned() const { return net_turn_; }
    const std::string& base_frame() const { return base_frame_; }
    const rclcpp::Time& odometry_stamp() const { return odometry_stamp_; }

    void begin_anew();
    void keep_between(double floor, double ceiling);
    void rebase(double x, double y, double yaw);
    // x, y and yaw of odom's origin in the run's frame.
    std::array<double, 3> odom() const { return {origin_[X], origin_[Y], origin_[YAW]}; }
    void restore_odom(const std::array<double, 3>& odom) { origin_ = {odom[0], odom[1], 0.0, 0.0, 0.0, odom[2]}; }
    Pose in_run(const Pose& odom) const { return out_of(origin_, odom); }

    void on_odometry(const nav_msgs::msg::Odometry& msg);
    void on_error(const ErrorMsg& msg);

   private:
    std::uint64_t send(SetpointMsg msg);
    SetpointMsg command() const;

    rclcpp::Clock::SharedPtr clock_;
    rclcpp::Logger logger_;
    rclcpp::Publisher<SetpointMsg>::SharedPtr publisher_;
    double floor_ = 0.0;
    double ceiling_ = 0.0;

    Pose origin_{};
    Pose pose_{};
    std::array<double, 3> velocity_{};  // [m/s] in the body
    double yaw_rate_ = 0.0;             // [rad/s]
    std::optional<double> last_yaw_;
    double net_turn_ = 0.0;
    std::string base_frame_;
    std::string odom_frame_;
    rclcpp::Time odometry_stamp_{0, 0, RCL_ROS_TIME};

    Pose targets_ = UNSET_POSE;
    double last_speed_ = 1.0;
    bool staying_up_ = false;
    bool limp_ = false;
    bool silent_ = false;
    // An earlier run's command must not pass for this run's.
    std::uint64_t next_id_;
    std::uint64_t last_resend_id_ = 0;
    SetpointMsg last_sent_;
    std::optional<ErrorMsg> error_;
    MissionClock::time_point heard_;
    MissionClock::time_point last_in_step_;
};

}
