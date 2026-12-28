#pragma once

#include "sub_control/axes.hpp"

#include <array>

#include <Eigen/Dense>

namespace sub_control {

inline constexpr int NUM_THRUSTERS = 8;

using ThrusterArray = std::array<double, NUM_THRUSTERS>;
using ThrusterFlags = std::array<bool, NUM_THRUSTERS>;

struct ThrusterGeometry {
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};  // [m]
    Eigen::Vector3d direction{Eigen::Vector3d::UnitX()};
};
using ThrusterGeometries = std::array<ThrusterGeometry, NUM_THRUSTERS>;

// Moments are about the CG.
class ThrusterAllocator {
   public:
    ThrusterAllocator() = default;
    ThrusterAllocator(const ThrusterGeometries& thrusters, const Eigen::Vector3d& center_of_gravity);

    static constexpr double LEAST_THRUST_COST = 1e-6;

    // Forces [N]
    ThrusterArray allocate(const Vector6d& wrench, const ThrusterArray& lower, const ThrusterArray& upper,
                           const Vector6d& axis_weights, double thrust_cost = LEAST_THRUST_COST) const;

    Vector6d wrench_from_forces(const ThrusterArray& forces) const;

    AxisFlags controllable_axes(const ThrusterFlags& usable, const std::array<int, NUM_DOF>& priority) const;

    bool moves_straight(const ThrusterFlags& usable) const;

   private:
    using Forces = Eigen::Matrix<double, NUM_THRUSTERS, 1>;
    using Effectiveness = Eigen::Matrix<double, NUM_DOF, NUM_THRUSTERS>;

    Forces solve(const Vector6d& wrench, const ThrusterArray& lower, const ThrusterArray& upper,
                 const Vector6d& axis_weights, double thrust_cost) const;

    Effectiveness b_{Effectiveness::Zero()};
    Effectiveness b_tilting_by_verticals_{Effectiveness::Zero()};
};

}
