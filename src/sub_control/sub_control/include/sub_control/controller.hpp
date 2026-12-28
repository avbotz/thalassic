#pragma once

#include "sub_control/axes.hpp"

#include <array>

#include <Eigen/Dense>
#include <Eigen/Geometry>

namespace sub_control {

// Low-speed Fossen model with diagonal mass and drag, in the body, moments about the CG.
struct VehicleModel {
    Eigen::Vector3d mass{30.0, 30.0, 30.0};  // [kg] with the water's added mass
    Eigen::Vector3d inertia{1.0, 1.0, 1.0};  // [kg m^2] with the water's
    double net_buoyancy{0.0};
    double buoyancy{0.0};                                         // [N]
    Eigen::Vector3d center_of_gravity{Eigen::Vector3d::Zero()};   // [m] in base_link
    Eigen::Vector3d center_of_buoyancy{Eigen::Vector3d::Zero()};  // [m] in base_link
    Vector6d linear_drag{Vector6d::Zero()};                       // [N/(m/s)], [N m/(rad/s)]
    Vector6d quadratic_drag{Vector6d::Zero()};                    // [N/(m/s)^2], [N m/(rad/s)^2]

    Vector6d inertias() const;
    Vector6d drag(const Vector6d& velocity) const;
    Vector6d restoring(const Eigen::Quaterniond& attitude) const;
};

// All three poles are at -w for 3w^2, w^3 and 3w.
struct ControlGains {
    Vector6d kp{Vector6d::Zero()};
    Vector6d ki{Vector6d::Zero()};
    Vector6d kd{Vector6d::Zero()};
};

// Pose in odom (ENU), velocities of base_link in the body (FLU).
struct VehicleState {
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
    Eigen::Vector3d linear_velocity{Eigen::Vector3d::Zero()};
    Eigen::Vector3d angular_velocity{Eigen::Vector3d::Zero()};

    // x, y, z, roll, pitch, yaw
    Vector6d pose() const;
};

// Translation in odom, ZYX Euler angles, and their rates.
struct ControlReference {
    Vector6d position{Vector6d::Zero()};
    Vector6d velocity{Vector6d::Zero()};
    Vector6d acceleration{Vector6d::Zero()};
};

enum class Feedback {
    NONE,
    INTEGRAL,
    FULL,
};
using AxisFeedback = std::array<Feedback, NUM_DOF>;

// Control law partitioning (Craig, "Introduction to Robotics", ch. 9; Fossen 2021, ch. 15):
//   tau = M a* + D(v_ref) v_ref + holding(q, q_ref) + w x J w
//   a*  = a_ref + Kd (v_ref - v) + Kp e + I
class MotionController {
   public:
    void set_model(const VehicleModel& model) { model_ = model; }
    void set_gains(const ControlGains& gains) { gains_ = gains; }
    const VehicleModel& model() const { return model_; }

    void reset();
    void forget_level_forces() { integral_world_.head<2>().setZero(); }
    void rotate_world(double yaw);

    Vector6d update(const VehicleState& state, const ControlReference& reference, const AxisFeedback& feedback,
                    double dt);
    // Anti-windup.
    void achieved(const Vector6d& wrench, double dt);

    Vector6d integral() const;

   private:
    struct BodyReference {
        Vector6d velocity;
        Vector6d acceleration;
        Vector6d position_error;
        Vector6d velocity_error;
    };
    BodyReference in_body(const VehicleState& state, const ControlReference& reference) const;
    void integrate(const BodyReference& reference, const Vector6d& world_velocity, double dt);
    void clamp_integrals();

    VehicleModel model_;
    ControlGains gains_;
    // Currents and buoyancy stay put in the world when the vehicle turns; what tilts it turns along.
    Eigen::Vector3d integral_world_{Eigen::Vector3d::Zero()};
    Eigen::Vector3d integral_body_rotation_{Eigen::Vector3d::Zero()};

    Vector6d command_{Vector6d::Zero()};
    AxisFeedback feedback_{};
    Eigen::Matrix3d body_to_world_{Eigen::Matrix3d::Identity()};
};

}
