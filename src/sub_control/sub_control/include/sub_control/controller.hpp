#ifndef SUB_CONTROL_CONTROLLER_HPP_
#define SUB_CONTROL_CONTROLLER_HPP_

#include "sub_control/utils.hpp"

#include <array>

#include <Eigen/Dense>

// Low-speed 6-DOF Fossen model (diagonal mass and drag, moments about the CG), body FLU. Feedforward only: its
// errors are a disturbance the feedback, integrators and observer remove.
struct VehicleModel {
    Eigen::Vector3d mass{30.0, 30.0, 30.0};                      // rigid-body plus added mass per body axis [kg]
    Eigen::Vector3d inertia{1.0, 1.0, 1.0};                      // rigid-body plus added inertia per body axis [kg m^2]
    double net_buoyancy{0.0};                                    // buoyancy minus weight [N]; positive floats
    double buoyancy{0.0};                                        // buoyancy alone [N], for its righting moment
    Eigen::Vector3d center_of_gravity{Eigen::Vector3d::Zero()};  // base_link [m]
    Eigen::Vector3d center_of_buoyancy{Eigen::Vector3d::Zero()};  // base_link [m]
    Vector6d linear_drag{Vector6d::Zero()};                       // [N/(m/s)], [N m/(rad/s)]
    Vector6d quadratic_drag{Vector6d::Zero()};                    // [N/(m/s)^2], [N m/(rad/s)^2]

    // Wrench [N, N m] holding against net buoyancy at attitude q and the righting moment at q_hold.
    Vector6d restoring_hold(const Eigen::Quaterniond& q, const Eigen::Quaterniond& q_hold) const;
    // Restoring wrench on the vehicle at q: -restoring_hold(q, q).
    Vector6d restoring(const Eigen::Quaterniond& q) const;
    // Drag wrench resisting body velocity nu.
    Vector6d drag(const Vector6d& nu) const;
    Vector6d inertia_vector() const;
};

// Per axis, normalized by mass/inertia: a = kp * position error + ki * integral + kd * velocity error.
// A critically damped triple pole at -w is kp = 3w^2, ki = w^3, kd = 3w.
struct ControlGains {
    Vector6d kp{Vector6d::Zero()};                                                     // [1/s^2]
    Vector6d ki{Vector6d::Zero()};                                                     // [1/s^3]
    Vector6d kd{Vector6d::Zero()};                                                     // [1/s]
    Vector6d integral_limit{(Vector6d() << 1.0, 1.0, 1.0, 6.0, 6.0, 6.0).finished()};  // [m/s^2], [rad/s^2]
    double anti_windup{5.0};                                                           // [1/s] back-calculation rate
    Vector6d observer_bandwidth{Vector6d::Zero()};  // [rad/s]; 0 turns the observer off on that axis
    // Fraction applied of each feedforward: reference acceleration, drag at reference velocity, restoring hold.
    double acceleration_feedforward{1.0};
    double drag_feedforward{1.0};
    double restoring_feedforward{1.0};
};

// Odom ENU pose, body FLU velocity at base_link.
struct VehicleState {
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
    Eigen::Vector3d linear_velocity{Eigen::Vector3d::Zero()};
    Eigen::Vector3d angular_velocity{Eigen::Vector3d::Zero()};
};

// Odom ENU translation, ZYX Euler angles, and their rates.
struct ControlReference {
    Vector6d position{Vector6d::Zero()};
    Vector6d velocity{Vector6d::Zero()};
    Vector6d acceleration{Vector6d::Zero()};
};

// Control law partitioning (Craig, "Introduction to Robotics", ch. 9; Fossen 2021, ch. 15):
//
//   tau = M a* + D(nu_ref) nu_ref + g_hold(q, q_ref) + w x J w - d_hat
//   a*  = a_ref + Kd (nu_ref - nu) + Kp e + I
//
// The model part decouples the axes into unit-mass double integrators, so one set of gains gives the same
// response everywhere. e is the world position error rotated into the body plus the geodesic attitude error; all
// body FLU. The integrators give up what they add to a command the thrusters cannot produce (achieved()), so they never
// wind up.
class MotionController {
   public:
    // Keeps the integrators (accelerations: their force scales with a new mass) and the disturbance estimate.
    void set_model(const VehicleModel& model);
    void set_gains(const ControlGains& gains);

    // Zeroes the integrators and the disturbance observer.
    void reset();

    // Back to what the integrators had of steady forces across the water when the vehicle last followed its reference:
    // that was the current, and the rest is what they gathered against something that held it.
    void restore_level_forces();

    // Turns the world-frame integrators by `yaw` about z, for when the frame turns (pose reset) but the forces don't.
    void rotate_world(double yaw);

    // Body wrench for this cycle. Inactive axes get feedforward only, integrators frozen; the `held` ones among them
    // also what their integrators have. While z tracks altitude, state.position.z() is the altitude.
    Vector6d update(const VehicleState& state, const ControlReference& reference,
                    const std::array<bool, NUM_DOF>& active, double dt, const std::array<bool, NUM_DOF>& held = {});

    // What the thrusters produced of the last update(); feeds anti-windup and the observer.
    void achieved(const Vector6d& wrench, double dt);

    // Body axes [m/s^2, rad/s^2].
    Vector6d integral() const;
    // Body [N, N m].
    const Vector6d& disturbance() const { return disturbance_; }

   private:
    void clamp_integrals();

    VehicleModel model_;
    ControlGains gains_;

    // World axes: buoyancy errors and currents are fixed in the world, so a yaw turn must not rotate them.
    Eigen::Vector3d integral_world_{Eigen::Vector3d::Zero()};
    Eigen::Vector2d following_{Eigen::Vector2d::Zero()};  // its level part when the vehicle last followed its reference
    Eigen::Vector3d integral_body_rotation_{Eigen::Vector3d::Zero()};

    // Last update(), kept for achieved().
    Vector6d command_{Vector6d::Zero()};
    std::array<bool, NUM_DOF> active_{};
    Eigen::Matrix3d rotation_{Eigen::Matrix3d::Identity()};
    Vector6d position_error_{Vector6d::Zero()};
    Vector6d velocity_error_{Vector6d::Zero()};

    // Momentum observer: d_hat tracks the unmodelled force at the observer bandwidth, from velocity alone.
    Vector6d disturbance_{Vector6d::Zero()};
    Vector6d observer_integral_{Vector6d::Zero()};
    Vector6d momentum_start_{Vector6d::Zero()};
    Vector6d momentum_{Vector6d::Zero()};
    Vector6d known_rate_{Vector6d::Zero()};  // model terms of the momentum rate this cycle, less thrust
    bool observer_started_{false};
};

#endif  // SUB_CONTROL_CONTROLLER_HPP_
