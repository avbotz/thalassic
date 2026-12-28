#pragma once

// The vehicle as sub_control moves it among the props, and as the EKF estimates it.

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>

#include <nav_msgs/msg/odometry.hpp>
#include <sub_control_interfaces/msg/error.hpp>
#include <sub_control_interfaces/msg/motion_setpoint.hpp>

#include "scenario.hpp"

using sub_control_interfaces::msg::MotionSetpoint;

class Hull {
   public:
    static constexpr double DT = 0.05;  // [s]
    // m from base_link, but AFLOAT is its z.
    static constexpr double AFLOAT = -0.31;
    static constexpr double FRONT = 0.49;
    static constexpr double REAR = 0.46;
    static constexpr double SIDE = 0.36;
    static constexpr double TOP = 0.38;
    static constexpr double BOTTOM = 0.21;

    Hull(const Scenario& scenario, const Props& props);

    void obey(const MotionSetpoint& msg);
    void hold();
    void let_go();
    nav_msgs::msg::Odometry odometry() const;
    sub_control_interfaces::msg::Error control_error() const;

    void step(double time);

    // odom's origin is where the vehicle was released.
    Place to_truth(const Place& odom) const { return from_frame(pose, to_frame(estimate, odom)); }
    Place to_odom(const Place& truth) const { return from_frame(estimate, to_frame(pose, truth)); }
    bool measured() const { return dvl && !among_crates(); }

    Place pose;
    Place velocity;
    Place estimate;
    bool dvl = true;
    bool caught = false;
    bool jaws_open = true;
    std::string up_against;
    std::map<std::string, double> hits;     // [s]
    std::map<std::string, double> touched;  // [s]

   private:
    std::string collision() const;
    void move();
    void reckon();
    bool swing_around(const Place& before, const std::array<double, 2>& wanted, double heading);
    void give_way(const Place& before);
    bool touches(double x, double y, double radius) const;
    bool touches_wall() const;
    bool touches_table(const Place& table) const;
    bool among_crates() const;

    const Scenario& scenario_;
    const Props& props_;
    const Place gate_;

    // By the last command: x, y, z, roll, pitch, yaw.
    std::uint64_t command_id_ = 0;
    std::array<std::uint8_t, 6> mode_{};
    std::array<double, 6> speed_{};
    std::array<double, 6> wanted_velocity_{};
    Place target_;
    double stream_ends_ = NEVER;  // [s]
    bool surfacing_ = false;

    double time_ = 0.0;  // [s]
    Place reckoned_;
    mutable std::array<double, 2> contact_{};
    double pushed_ = 0.0;        // [rad]
    double pushed_until_ = 0.0;  // [s]
};
