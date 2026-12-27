#pragma once

// The vehicle as sub_control moves it among the props, and as the EKF has it. It goes to its targets at sub_control's
// speeds, is held by what it runs into, and knows where it is as well as the DVL and the gyro tell.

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
    static constexpr double DT = 0.05;  // s
    // Of base_link, which is in the middle of the hull, m.
    static constexpr double AFLOAT = -0.31;
    static constexpr double FRONT = 0.49;
    static constexpr double REAR = 0.46;
    static constexpr double SIDE = 0.36;
    static constexpr double TOP = 0.38;
    static constexpr double BOTTOM = 0.21;

    Hull(const Scenario &scenario, const Props &props);

    // --- sub_control and the EKF

    void obey(const MotionSetpoint &msg);
    // Stays where it is, as after a pose reset, or lets go of the vehicle, which floats up. Either forgets the command.
    void hold();
    void let_go();
    nav_msgs::msg::Odometry odometry() const;
    sub_control_interfaces::msg::Error control_error() const;

    void step(double time);

    // --- What is so

    // From odom, whose origin is where the vehicle was released, and the other way round.
    Place to_truth(const Place &odom) const { return from_frame(pose, to_frame(estimate, odom)); }
    Place to_odom(const Place &truth) const { return from_frame(estimate, to_frame(pose, truth)); }
    // Whether the DVL has the bottom.
    bool measured() const { return dvl && !among_crates(); }

    Place pose;      // in truth
    Place velocity;  // m/s of the pool, rad/s
    Place estimate;  // in odom
    bool dvl = true;
    bool caught = false;                    // in a rope, say
    bool jaws_open = true;                  // the gripper's
    std::string up_against;                 // in the last step; empty if nothing
    std::map<std::string, double> hits;     // what it ran into, and when first, s
    std::map<std::string, double> touched;  // for how long in all, s

   private:
    // What it would be up against where it is; empty if nothing.
    std::string collision() const;
    void move();
    void reckon();
    bool swing_around(const Place &before, const std::array<double, 2> &wanted, double heading);
    void give_way(const Place &before);
    bool touches(double x, double y, double radius) const;
    bool touches_wall() const;
    bool touches_table(const Place &table) const;
    bool among_crates() const;

    const Scenario &scenario_;
    const Props &props_;
    const Place gate_;  // where the walls are seen from

    // The last command, and its axes: x, y, z, roll, pitch, yaw.
    std::uint64_t command_id_ = 0;
    std::array<std::uint8_t, 6> mode_{};
    std::array<double, 6> speed_{};  // of sub_control's limits
    std::array<double, 6> wanted_velocity_{};
    Place target_;                // in odom
    double stream_ends_ = NEVER;  // s
    bool surfacing_ = false;

    double time_ = 0.0;  // s
    Place reckoned_;     // the pose that the estimate goes by
    // Where on the hull it is up against something, and how far that turns it from where it should be heading.
    mutable std::array<double, 2> contact_{};
    double pushed_ = 0.0;        // rad
    double pushed_until_ = 0.0;  // s
};
