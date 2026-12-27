#ifndef SUB_CONTROL_TEST_POOL_HPP_
#define SUB_CONTROL_TEST_POOL_HPP_

// The real sub_control node in a simulated pool. The pool plays everything around it: the hull, the sensors, the EKF,
// the crew and the mission. They share simulated time and take turns, one control cycle at a time, so a minute of
// flight takes about a second and is the same every time. Tests act and look only through topics, services and
// parameters, and at where the hull really is.

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <sub_control_interfaces/msg/controller_status.hpp>
#include <sub_control_interfaces/msg/error.hpp>
#include <sub_control_interfaces/msg/motion_setpoint.hpp>
#include <sub_control_interfaces/msg/pose_reset.hpp>

#include "hull.hpp"

using sub_control_interfaces::msg::MotionSetpoint;

constexpr double DEG = std::numbers::pi / 180.0;

inline double yaw_of(const Eigen::Isometry2d& pose) { return Eigen::Rotation2Dd(pose.rotation()).smallestAngle(); }

class Pool : public ::testing::Test {
   public:
    static constexpr double DT = 0.02;  // [s] a control cycle
    static constexpr auto KEEP = MotionSetpoint::KEEP;
    static constexpr auto POSITION = MotionSetpoint::POSITION;
    static constexpr auto VELOCITY = MotionSetpoint::VELOCITY;
    static constexpr auto HOLD = MotionSetpoint::HOLD;
    static constexpr auto EFFORT = MotionSetpoint::EFFORT;

    Pool();
    ~Pool() override;
    static void SetUpTestSuite();
    static void TearDownTestSuite();
    // sub_control runs, killed, with the settings that the vehicle flies with.
    void SetUp() override;
    void TearDown() override;

    // --- The crew

    void kill(bool killed);
    // Killed for a moment, then released: it is armed, the odom frame begins where it is, and nothing moves yet.
    void release();
    // Released, and holding 0, 0, -depth.
    void release_at_depth(double depth);
    // Whether sub_control took it.
    bool set(const std::map<std::string, double>& parameters);
    bool set(const std::string& parameter, double value) { return set({{parameter, value}}); }
    double get(const std::string& parameter) const;
    bool ask_for_pose_reset();

    // --- The mission

    struct Target {
        double x, y, z, yaw;  // odom [m, rad]
    };
    static MotionSetpoint to(const Target& target, double speed = 0.0);
    static MotionSetpoint nothing();         // on any axis: lets go
    std::uint64_t send(MotionSetpoint msg);  // its id
    void go(const Target& target, double speed = 0.0) { send(to(target, speed)); }
    bool accepted() const { return status.command_id == id_ && !status.command_rejected; }

    // --- Time

    void cycle();
    void fly(double seconds);
    bool until(const std::function<bool()>& done, double limit = 10.0);
    // The most that `what` comes to meanwhile.
    double most(double seconds, const std::function<double()>& what);

    // --- What is so

    bool pushing() const;
    // Whether no thruster turns for so long.
    bool still(double seconds);
    // Whether that diagnostic has the words, as it was last published.
    bool says(const std::string& diagnostic, const std::string& words);
    double tilt() const;
    // Where the hull really is, in the EKF's odom frame.
    Target place() const;
    double distance(const Target& target) const;
    const Eigen::Isometry2d& odom() const { return odom_; }  // in the pool
    double odom_since() const { return odom_since_; }        // [s] when it was last moved
    double drift() const { return drift_.norm(); }           // [m] of the EKF's estimate

    HullModel hull;
    double bottom = -4.0;  // [m] of z

    sub_control_interfaces::msg::ControllerStatus status;
    sub_control_interfaces::msg::Error error;
    bool armed = false;
    std::vector<sub_control_interfaces::msg::PoseReset> resets;
    std::map<std::string, std::string> diagnostics;

    // --- Faults

    struct Sensors {
        bool ekf{true}, imu{true}, dvl{true}, depth{true}, altitude{true};
    };
    Sensors sensors;
    bool unsure_of_depth = false;  // the EKF is
    bool garbled = false;          // every other odometry and IMU message has no numbers in it

    // Another process, which counts from zero. Without its service nobody can move its frame.
    void start_ekf(bool with_set_pose = true);
    void start_node(const std::map<std::string, double>& parameters = {});
    void stop_node();
    void crash();

    static const std::vector<std::string>& thruster_names();
    // It dies, or is mended; `told`: and sub_control is told.
    void break_thruster(int thruster, bool broken = true, bool told = true);

   private:
    void connect();
    void estimate_at(const Eigen::Isometry2d& pose);
    void estimate();
    void sense();
    void check_laws();

    struct Ros;
    std::unique_ptr<Ros> ros_;
    std::int64_t time_ns_ = 100'000'000'000;
    std::uint64_t id_ = 0;
    bool killed_ = true;
    ThrusterArray thrust_{};
    ThrusterArray last_thrust_{};

    // The EKF's: its frame in the pool, how far its estimate is off in that, and its velocity in the body. Between DVL
    // readings it goes by what sub_control reckons.
    Eigen::Isometry2d odom_{Eigen::Isometry2d::Identity()};
    double odom_since_ = 0.0;
    Eigen::Vector2d drift_{Eigen::Vector2d::Zero()};
    Eigen::Vector3d velocity_{Eigen::Vector3d::Zero()};
    Eigen::Vector3d reckoned_{Eigen::Vector3d::Zero()};
    double since_dvl_ = 0.0, since_depth_ = 0.0;  // [s]
};

#endif  // SUB_CONTROL_TEST_POOL_HPP_
