#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <optional>
#include <string>

#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sub_control_interfaces/msg/error.hpp"
#include "sub_control_interfaces/msg/motion_setpoint.hpp"
#include "sub_mission/mission_clock.hpp"

// MotionSetpoint's axes. Positions and attitudes in odom (ENU: z up, so 1 m deep is -1; yaw counter-clockwise),
// velocities in body FLU along the heading.
enum Axis : std::size_t { X, Y, Z, ROLL, PITCH, YAW };
using Pose = std::array<double, 6>;
using Axes = std::array<bool, 6>;

constexpr double UNSET = std::numeric_limits<double>::quiet_NaN();
constexpr Pose UNSET_POSE = {UNSET, UNSET, UNSET, UNSET, UNSET, UNSET};

// How close control/error must come for a move to count as arrived, unless the tree asks for closer.
constexpr double POSITION_TOLERANCE = 0.25;    // m
constexpr double ANGLE_TOLERANCE = 0.0872665;  // rad, 5 deg

// To [-pi, pi]; NaN for an infinite angle.
inline double normalizeAngle(const double angle) { return std::remainder(angle, 2.0 * M_PI); }

// A pose given in a frame at `origin`, upright: its yaw turns x and y, everything else adds.
Pose outOf(const Pose &origin, const Pose &local);
// The inverse: a pose in the frame at `origin`.
Pose into(const Pose &origin, const Pose &pose);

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
    // Lowest altitude target: closing, the gripper's jaws reach 0.28 m below base_link.
    static constexpr double MIN_ALTITUDE = 0.35;  // m

    explicit Vehicle(rclcpp::Node &node);

    // Where base_link's z must stay, whatever a tree or a prop's frame asks for: a breach outside the octagon ends the
    // run. Every target is moved inside, with a warning; only rise() passes the ceiling.
    double ceiling = -0.55;  // m
    double floor = -1.75;    // m

    // The run is over, and with it the vehicle this mission's: nothing is sent any more, not even a stop.
    bool silent = false;

    // Each command sends one MotionSetpoint, changing only the axes it names, and returns its id for progress().
    // Targets on the finite axes, approached at `speed` of sub_control's limits; z is height above the bottom if
    // `altitude`. x and y share a mode: giving one keeps the other at its target.
    std::uint64_t moveTo(const Pose &target, bool altitude = false, double speed = 1.0);
    // z above the ceiling, to surface. The next command that names x or y dives again: sideways is out of the octagon.
    std::uint64_t rise(double z, double speed);
    // Once up there, a steady push that keeps it up, also with something in the gripper. After a target out of its
    // reach sub_control would spend all the thrust there is, with none left to steer.
    std::uint64_t stayUp();
    // All thrust off. At the surface the vehicle floats, and divers can come near.
    std::uint64_t goLimp();
    // Velocities on the finite axes, held until STREAM_TIMEOUT: resend to keep going. x and y share a mode: giving
    // one sets the other to zero.
    std::uint64_t drive(const Pose &velocity);
    // The axes brake and hold where they come to rest; roll and pitch come level.
    std::uint64_t hold(const Axes &axes);
    std::uint64_t stop();
    // Every standing target once more, after sub_control let go of them (a pose reset, its own crash). Or goLimp()
    // again, if that was the last command.
    void resend();
    // Whether sub_control has taken up the last command.
    bool answered() const { return error && error->command_id >= last_sent.id; }
    // Whether it has not for half a second: the command is lost.
    bool unanswered() const;
    // Whether sub_control listens yet: somebody does besides the mission itself, which hears what others command.
    bool connected() const { return publisher->get_subscription_count() > 1; }
    // Whether a command on the same topic is this one's own.
    bool sent(const rclcpp::MessageInfo &info) const { return *publisher == info.get_rmw_message_info().publisher_gid; }

    enum class Progress {
        PENDING,  // sub_control has not taken it up yet, so its errors are about something else
        MOVING,
        ARRIVED,
        REJECTED,
        LOST,  // sub_control has given the target up, e.g. an altitude the DVL no longer measures
    };
    // Whether sub_control took up command `id` and has brought `axes` within tolerance. An axis nothing measures does
    // not arrive, as its error is a guess, unless being there by dead reckoning will do.
    Progress progress(std::uint64_t id, const Axes &axes, double position = POSITION_TOLERANCE,
                      double angle = ANGLE_TOLERANCE, bool dead_reckoned = false) const;
    // What control/error still says: meters over the position axes together, and the largest angle.
    double distance(const Axes &axes) const;
    double angle(const Axes &axes) const;
    bool measures(const Axes &axes) const;
    // Under 0.03 m/s and 0.03 rad/s.
    bool still() const;
    // Whether control/error is under half a second old.
    bool controlled() const;

    // An axis's target, or its measured value if it holds none (moving at a velocity, or unset since the release).
    double target(std::size_t axis) const;
    bool altitudeHeld() const { return altitude; }
    // Whether rise() is what last moved z.
    bool surfacing() const { return !altitude && targets[Z] > ceiling; }
    const Pose &measured() const { return pose; }
    // How far it has turned in all since the run began, rad; positive is to the left.
    double turned() const { return net_turn; }

    void onOdometry(const nav_msgs::msg::Odometry &msg);
    void onError(const ErrorMsg &msg);
    // sub_control re-zeroed the pose for a new run and holds where it is, so no target still stands.
    void onNewRun();
    // It re-zeroed the pose during a run, at `x`, `y`, `yaw` of the old frame. The mission keeps the run's first frame:
    // targets, props and saved poses stay valid, and only what crosses this class is converted.
    void onRebase(double x, double y, double yaw);
    // A pose sub_control or sub_vision gives, in the run's frame.
    Pose inRun(const Pose &odom) const { return outOf(origin, odom); }
    // odom's place in the run's frame.
    Pose origin{};

    // Wait for sub_control to receive what was sent before the process exits.
    void flush();

    // Public for tests.
    Pose pose{};
    std::array<double, 3> velocity{};  // m/s, body
    double yaw_rate = 0.0;             // rad/s
    double net_turn = 0.0;             // rad
    bool counting = false;             // false until the run's first odometry
    Pose targets = UNSET_POSE;
    bool altitude = false;
    bool staying_up = false;
    bool limp = false;
    std::optional<ErrorMsg> error;
    SetpointMsg last_sent;
    std::function<void(const SetpointMsg &)> on_sent;
    // base_link's frame, from the odometry; the tools' frames share its prefix.
    std::string base_frame;
    rclcpp::Time odometry_stamp{0, 0, RCL_ROS_TIME};

   private:
    std::uint64_t send(SetpointMsg msg);
    SetpointMsg command() const;
    double withinLimits(double z, bool altitude) const;
    bool refused(std::uint64_t id) const;

    rclcpp::Clock::SharedPtr clock;
    rclcpp::Logger logger;
    rclcpp::Publisher<SetpointMsg>::SharedPtr publisher;
    // Unique per process and increasing, so an echo of an earlier run's command can't pass for this run's.
    std::uint64_t next_id;
    // The last resend(): errors and rejections from before it are void.
    std::uint64_t resent = 0;
    // The speed of the last command with a target.
    double pace = 1.0;
    // The ids from `first` to `last` include a rejected one: control/error only names the last of a batch.
    struct Refusal {
        std::uint64_t first, last;
    };
    std::deque<Refusal> refusals;
    // The latest command_id of control/error, which itself falls back to 0 when sub_control lets go of the targets.
    std::uint64_t judged = 0;
    MissionClock::time_point heard;
    // When control/error last had the last command, or that was sent.
    MissionClock::time_point in_step;
};
