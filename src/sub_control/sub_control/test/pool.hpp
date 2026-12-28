#pragma once

// The real sub_control node. The pool plays everything around it: the hull, the sensors, the EKF, the crew and the
// mission.
// They share simulated time and take turns, so a run is the same every time.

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

class Pool : public ::testing::Test {
   public:
    static constexpr double DT = 0.02;  // [s]
    static constexpr auto KEEP = MotionSetpoint::KEEP;
    static constexpr auto POSITION = MotionSetpoint::POSITION;
    static constexpr auto VELOCITY = MotionSetpoint::VELOCITY;
    static constexpr auto HOLD = MotionSetpoint::HOLD;
    static constexpr auto EFFORT = MotionSetpoint::EFFORT;

    Pool();
    ~Pool() override;
    static void SetUpTestSuite();
    static void TearDownTestSuite();
    void SetUp() override;
    void TearDown() override;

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

    struct Target {
        double x, y, z, yaw;
    };
    static MotionSetpoint to(const Target& target, double speed = 0.0);
    static MotionSetpoint nothing();
    std::uint64_t send(MotionSetpoint msg);
    void go(const Target& target, double speed = 0.0) { send(to(target, speed)); }
    bool accepted() const { return status.command_id == id_ && !status.command_rejected; }

    void cycle();
    void fly(double seconds);
    bool until(const std::function<bool()>& done, double limit = 10.0);
    // The most that `what` comes to meanwhile.
    double most(double seconds, const std::function<double()>& what);

    bool pushing() const;
    // Whether no thruster turns for so long.
    bool still(double seconds);
    bool says(const std::string& diagnostic, const std::string& words);
    double tilt() const;
    // Where the hull really is, in the EKF's odom frame.
    Target place() const;
    double distance(const Target& target) const;
    const Eigen::Isometry2d& odom() const { return odom_; }
    double odom_since() const { return odom_since_; }  // [s]
    double drift() const { return drift_.norm(); }     // [m]

    HullModel hull;
    double bottom = -4.0;  // [m]

    sub_control_interfaces::msg::ControllerStatus status;
    sub_control_interfaces::msg::Error error;
    bool armed = false;
    std::vector<sub_control_interfaces::msg::PoseReset> resets;
    std::map<std::string, std::string> diagnostics;

    struct Sensors {
        bool ekf{true}, imu{true}, dvl{true}, depth{true}, altitude{true};
    };
    Sensors sensors;
    bool unsure_of_depth = false;
    bool garbled = false;

    // Another process, which counts from zero. Without its service nobody can move its frame.
    void start_ekf(bool with_set_pose = true);
    void start_node(const std::map<std::string, double>& parameters = {});
    void stop_node();
    void crash();

    static const std::vector<std::string>& thruster_names();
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

    // Between DVL readings it goes by what sub_control reckons.
    Eigen::Isometry2d odom_{Eigen::Isometry2d::Identity()};
    double odom_since_ = 0.0;
    Eigen::Vector2d drift_{Eigen::Vector2d::Zero()};
    Eigen::Vector3d velocity_{Eigen::Vector3d::Zero()};
    Eigen::Vector3d reckoned_{Eigen::Vector3d::Zero()};
    double since_dvl_ = 0.0, since_depth_ = 0.0;  // [s]
};
