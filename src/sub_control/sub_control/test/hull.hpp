#pragma once

#include "sub_control/allocator.hpp"
#include "sub_control/controller.hpp"
#include "sub_control/rotations.hpp"
#include "sub_control/thruster_curve.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

#include <Eigen/Dense>

using namespace sub_control;

// base_link (FLU): 0-3 vertical, 4-7 vectored horizontal
inline ThrusterGeometries marlin_thrusters() {
    const double s = std::numbers::sqrt2 / 2.0;
    ThrusterGeometries t;
    t[0] = {{0.22, 0.2283, -0.012}, {0.0, 0.0, -1.0}};
    t[1] = {{0.22, -0.2283, -0.012}, {0.0, 0.0, -1.0}};
    t[2] = {{-0.22, 0.2283, -0.012}, {0.0, 0.0, -1.0}};
    t[3] = {{-0.22, -0.2283, -0.012}, {0.0, 0.0, -1.0}};
    t[4] = {{0.341, 0.2665, 0.0788}, {s, -s, 0.0}};
    t[5] = {{0.341, -0.2665, 0.0788}, {s, s, 0.0}};
    t[6] = {{-0.319, 0.2885, 0.0788}, {s, s, 0.0}};
    t[7] = {{-0.319, -0.2885, 0.0788}, {s, -s, 0.0}};
    return t;
}

inline constexpr ThrusterFlags LEFT_HANDED{false, true, true, false, false, true, true, false};

class HullModel {
   public:
    Eigen::Vector3d mass{80.0, 85.0, 130.0};  // [kg]
    Eigen::Vector3d inertia{7.0, 9.5, 8.0};   // [kg m^2]
    Vector6d linear_drag{{38.0, 28.0, 80.0, 4.0, 5.0, 3.0}};
    Vector6d quadratic_drag{{130.0, 170.0, 60.0, 2.0, 3.0, 5.0}};
    double weight{400.0}, buoyancy{414.0};              // [N]
    Eigen::Vector3d center_of_gravity{0.0, 0.0, 0.07};  // [m]
    Eigen::Vector3d center_of_buoyancy{-0.002, 0.001, 0.15};
    Eigen::Vector3d current_force{Eigen::Vector3d::Zero()};  // [N] in the pool's axes
    ThrusterArray effectiveness{1, 1, 1, 1, 1, 1, 1, 1};
    double wall{std::numeric_limits<double>::infinity()};  // [m] of x in the pool

    VehicleState state;

    void step(const ThrusterArray& command, double dt) {
        const Vector6d thrust = thrust_of(command);
        constexpr int SUBSTEPS = 10;
        const double h = dt / SUBSTEPS;
        Vector6d inertias;
        inertias << mass, inertia;
        for (int k = 0; k < SUBSTEPS; ++k) {
            const Eigen::Matrix3d body_to_pool = state.orientation.toRotationMatrix();
            const Eigen::Vector3d up = body_to_pool.transpose().col(2);
            Vector6d velocity;
            velocity << state.linear_velocity, state.angular_velocity;
            Vector6d force = thrust - linear_drag.cwiseProduct(velocity) -
                             quadratic_drag.cwiseProduct(velocity.cwiseAbs().cwiseProduct(velocity));
            force.head<3>() += (buoyancy - weight) * up + body_to_pool.transpose() * current_force;
            force.tail<3>() += (center_of_buoyancy - center_of_gravity).cross(buoyancy * up);
            force.head<3>() -= state.angular_velocity.cross(mass.cwiseProduct(state.linear_velocity));
            force.tail<3>() -= state.angular_velocity.cross(inertia.cwiseProduct(state.angular_velocity));
            velocity += h * force.cwiseQuotient(inertias);
            state.linear_velocity = velocity.head<3>();
            state.angular_velocity = velocity.tail<3>();
            const Eigen::Vector3d turn = h * state.angular_velocity;
            state.orientation = (state.orientation * Eigen::AngleAxisd(turn.norm(), turn.normalized())).normalized();
            Eigen::Vector3d over_ground = state.orientation * state.linear_velocity;
            if (state.position.x() >= wall && over_ground.x() > 0.0) {
                over_ground.setZero();
                state.linear_velocity.setZero();
            }
            state.position += h * over_ground;
            if (state.position.z() > 0.0) {
                state.position.z() = 0.0;
                over_ground.z() = std::min(over_ground.z(), 0.0);
                state.linear_velocity = state.orientation.conjugate() * over_ground;
            }
        }
    }

    Eigen::Vector3d rpy() const { return rpy_from_quaternion(state.orientation); }
    Eigen::Isometry2d above() const {
        return Eigen::Translation2d(state.position.head<2>()) * Eigen::Rotation2Dd(rpy().z());
    }

    Vector6d thrust_of(const ThrusterArray& command) const {
        Vector6d wrench = Vector6d::Zero();
        const ThrusterGeometries thrusters = marlin_thrusters();
        static const ThrusterCurve curve(16.0);
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            const Eigen::Vector3d force =
                effectiveness[t] * curve.force(command[t], LEFT_HANDED[t]) * thrusters[t].direction;
            wrench.head<3>() += force;
            wrench.tail<3>() += (thrusters[t].position - center_of_gravity).cross(force);
        }
        return wrench;
    }
};
