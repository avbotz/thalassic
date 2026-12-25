#ifndef SUB_CONTROL_SAFETY_HPP_
#define SUB_CONTROL_SAFETY_HPP_

#include "sub_control/controller.hpp"
#include "sub_control/utils.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Geometry>

// Clock seconds. Infinite if no stamp or more than `max_lead` ahead (clock went back, or an unsynced sender clock
// like the DVL's), zero if slightly ahead.
double message_age(const std::optional<double>& stamp, double now, double max_lead);

struct ArmingInputs {
    bool kill_cycle_seen{false};  // the kill switch has been engaged since startup
    double state_age{0.0};        // [s] odometry/filtered
    double imu_age{0.0};          // [s] attitude and rates
    double z_variance{0.0};       // [m^2] in odometry/filtered: small while depth is fused, or not long ago
    double depth_age{0.0};        // [s] odometry/depth
};

struct ArmingLimits {
    bool require_kill_cycle{true};
    double state_timeout{0.5};
    double attitude_timeout{1.0};
    double z_variance_max{0.07};
    double depth_timeout{2.0};
};

// Why sub_control may not arm on a kill-switch release (empty if it may). Needs the switch engaged since startup,
// so a stack (re)started released does not drive off. No DVL needed: x/y feedback waits for bottom lock.
std::vector<std::string> arming_blockers(const ArmingInputs& inputs, const ArmingLimits& limits);

// What the loop does with each axis, from what is measured and what the thrusters can still move.
struct AxisRoles {
    std::array<bool, NUM_DOF> follows{};   // no reference of its own: it follows the vehicle
    std::array<bool, NUM_DOF> feedback{};  // the controller acts on its error
    std::array<bool, NUM_DOF> holds{};  // not on that, but what its integrator has learnt of steady forces still counts
};

// `reckoned`: x and y are not measured, but go on by the model alone. `controllable` is about body axes, x and y
// references about odom's: with surge or sway gone, the vehicle still goes with the other. Not if that pushes it
// sideways as well (`straight` false).
AxisRoles axis_roles(bool xy_measured, bool reckoned, bool z_measured, const std::array<bool, NUM_DOF>& controllable,
                     bool straight = true);

// Whether something holds the vehicle: it ran into it, or it has been pulled somewhere for a while and has not gone
// there. All that predicts its motion goes by the reference, and in a gap of the DVL's would walk away from where it
// is.
class Hindrance {
   public:
    // At each reading of the DVL: when [s], how fast it goes over ground, in the DVL's own axes, how fast the EKF has
    // it go, and the pull on it in x and y of odom [m/s]: how fast its reference goes, and how far that is ahead of it,
    // to be made up in a second. The reference may have come to rest there.
    void measured(double time, const Eigen::Vector2d& velocity, double estimated, const Eigen::Vector2d& pull);
    // In every cycle: how far its heading is off its reference's [rad], and how fast that turns [rad/s]. What stops a
    // vehicle also turns it, as that is hardly ever right ahead of its middle, and nothing else turns it so far within
    // a silence of the DVL: from then on it is held, until it is pulled back, as that may have given way.
    void turned(double now, double heading_error, double rate, const Eigen::Vector2d& pull);
    // How many of the last readings say that something stopped it, once for each reading, else none. The EKF, which
    // does not expect it of a vehicle that cannot brake like that, takes them for nonsense. So may two be; it takes a
    // third that agrees, unless the DVL has fallen silent since. At any time `now` [s], and from then on it is held.
    int stopped(double now);
    // Whether it holds a vehicle that is `at` [m] by the EKF and pulled that way. Without readings the last ones stand,
    // but only about there, and for the way it was held: the way back may be free, and from a little further back the
    // way around. Straight on it would come up against the same thing again.
    bool holds(double now, const Eigen::Vector2d& at, const Eigen::Vector2d& pull);
    // Whether it is pulled back from what held it last, and had not got past that, going on that way at more than
    // 0.1 m/s. Once each time.
    bool left(const Eigen::Vector2d& velocity, const Eigen::Vector2d& pull);
    // Whether there has been no reading for so long that it may have got free without anybody knowing.
    bool silent(double now) const;
    void reset() { *this = Hindrance{}; }

   private:
    struct Reading {
        double time{0.0};
        Eigen::Vector2d velocity{Eigen::Vector2d::Zero()};
        bool slower{false};  // than the EKF had it
    };
    std::optional<Reading> last_;
    int agreeing_{0};  // up to the last one
    bool told_{false};
    // [rad] So far off its heading to either side it lately was by itself, at the DVL's readings, up to this one.
    double left_{0.0}, right_{0.0};
    std::optional<double> heading_at_;
    double fastest_{0.0};     // [rad/s] that its reference has turned since then
    bool pushed_{false};      // farther than that, since then
    bool by_heading_{false};  // nothing else says that it is held
    std::optional<double> since_;
    Eigen::Vector2d way_{Eigen::Vector2d::Zero()};
    std::optional<Eigen::Vector2d> place_;              // [m] where it was held without readings
    bool away_{false};                                  // it has got away from there since
    Eigen::Vector2d against_{Eigen::Vector2d::Zero()};  // which way it was held last
};

// Where the origin of a new odom frame lies in the old one, if `next` cannot be where the vehicle got to in `elapsed`
// seconds from `last`: the EKF restarted from zero (`restarted`), or it is more than `distance` [m] further than the
// way it was going, as after a step of the clock. `heading` is the vehicle's in the old frame at `next`, if the IMU can
// tell; its turning rate is only a guess. A heading that jumps alone is no new frame: after a gap in the IMU's data the
// estimate is what was off, and is being put right.
std::optional<Eigen::Isometry2d> frame_shift(const VehicleState& last, const VehicleState& next, double elapsed,
                                             bool restarted, std::optional<double> heading, double distance = 0.5);

// Which process publishes a topic: the id of its publisher.
using PublisherId = std::array<std::uint8_t, 16>;

// What a sub_control that takes over a run from one that crashed has to know of it.
struct RunState {
    std::uint32_t pose_resets{0};  // so far, which it counts on from
    // The vehicle has been asked for motion, and not let go since; if not, no thrust. Nor if it was on its way up: it
    // floats, and nobody may have heard the mission let go of it there.
    bool commanded{false};
    PublisherId ekf{};                                  // whose frame it was in: another one's is a new frame
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};  // of the vehicle in it
    double yaw{0.0};
    double heading_offset{0.0};  // [rad] yaw less the IMU's own; NaN if not known
};

// Lets a sub_control that crashed during a run go on with it, instead of waiting for a kill cycle nobody can give it:
// a file refreshed while armed, and removed by a kill or an orderly exit. For /dev/shm, so a reboot clears it.
class RunMarker {
   public:
    explicit RunMarker(std::filesystem::path path) : path_(std::move(path)) {}

    // At `uptime` [s] since boot. False if it could not be written.
    bool refresh(double uptime, const RunState& run) const;
    void clear() const;
    // The run that was under way less than `max_age` ago, or nothing.
    std::optional<RunState> find(double uptime, double max_age) const;

   private:
    std::filesystem::path path_;
};

#endif  // SUB_CONTROL_SAFETY_HPP_
