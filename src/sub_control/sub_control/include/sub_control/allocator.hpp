#ifndef SUB_CONTROL_ALLOCATOR_HPP_
#define SUB_CONTROL_ALLOCATOR_HPP_

#include "sub_control/utils.hpp"

#include <array>

#include <Eigen/Dense>

// In base_link (FLU).
struct ThrusterGeometry {
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};    // [m]
    Eigen::Vector3d direction{Eigen::Vector3d::UnitX()};  // unit vector along the mounted +X
    bool reversed{false};                                 // left-hand propeller
};

using ThrusterArray = std::array<double, NUM_THRUSTERS>;
using ThrusterGeometries = std::array<ThrusterGeometry, NUM_THRUSTERS>;
using AxisFlags = std::array<bool, NUM_DOF>;

// Body wrench [Fx, Fy, Fz, Mx, My, Mz] (FLU, moments about the CG) -> force along each thruster's mounted +X.
class ThrusterAllocator {
   public:
    ThrusterAllocator() = default;
    ThrusterAllocator(const ThrusterGeometries& thrusters, const Eigen::Vector3d& center_of_gravity);

    // Small enough to only choose within B's null space, nonzero so the solution is unique (strictly convex).
    static constexpr double LEAST_THRUST_COST = 1e-6;

    // Forces [N] within [lower, upper] minimizing ||W (B f - wrench)||^2 + thrust_cost ||f||^2: at the least cost, the
    // wrench and then the least power; a higher one gives up wrench, on the lightest axes first. Axis weights should
    // differ by orders of magnitude to act as priorities. Failed: lower == upper == 0.
    ThrusterArray allocate(const Vector6d& wrench, const ThrusterArray& lower, const ThrusterArray& upper,
                           const Vector6d& axis_weights, double thrust_cost = LEAST_THRUST_COST) const;

    // B * forces.
    Vector6d wrench_from_forces(const ThrusterArray& forces) const;

    // Axes the usable thrusters can move independently, taken in `priority` order (most important first):
    // an axis whose row of B depends on rows already kept is uncontrollable.
    AxisFlags controllable_axes(const std::array<bool, NUM_THRUSTERS>& usable,
                                const std::array<int, NUM_DOF>& priority) const;

    // Whether they can push along x or y without pushing across it as well. Two horizontals at opposite corners only
    // push along one diagonal.
    bool moves_straight(const std::array<bool, NUM_THRUSTERS>& usable) const;

    const Eigen::Matrix<double, NUM_DOF, NUM_THRUSTERS>& matrix() const { return b_; }

   private:
    using Forces = Eigen::Matrix<double, NUM_THRUSTERS, 1>;

    Forces solve(const Vector6d& wrench, const ThrusterArray& lower, const ThrusterArray& upper,
                 const Vector6d& axis_weights, double thrust_cost) const;

    Eigen::Matrix<double, NUM_DOF, NUM_THRUSTERS> b_{Eigen::Matrix<double, NUM_DOF, NUM_THRUSTERS>::Zero()};
    // b_ without the roll and pitch of thrusters that push level. They pass close to the CG: with the verticals
    // saturated, the optimum would run them flat out sideways for the little roll there is in it.
    Eigen::Matrix<double, NUM_DOF, NUM_THRUSTERS> control_b_{Eigen::Matrix<double, NUM_DOF, NUM_THRUSTERS>::Zero()};
};

struct ThrusterSettings {
    double power_limit{1.0};                       // max |normalized command| of any one thruster, in [0, 1]
    double current_limit{60.0};                    // [A] all eight may draw together; 0 or less stops them
    ThrusterArray health{1, 1, 1, 1, 1, 1, 1, 1};  // fraction of nominal thrust each delivers; 0 failed
    std::array<bool, NUM_THRUSTERS> reversed{};    // left-hand propellers
    Vector6d axis_weights{Vector6d::Ones()};
    double max_command_rate{0.0};  // [1/s] slew limit on each normalized command; 0 off
};

struct ThrusterOutput {
    ThrusterArray force{};    // [N] along each mounted +X, as actually commanded
    ThrusterArray command{};  // normalized, for the ESCs
    std::array<bool, NUM_THRUSTERS> saturated{};
    Vector6d achieved{Vector6d::Zero()};  // wrench those forces produce
    double current{0.0};                  // [A] the commands draw together
    bool current_limited{false};          // thrust was given up to stay within current_limit
};

// Allocates `wrench` within each thruster's health-scaled range and the current limit, converts through the T200 curve,
// slew-limits from `previous`, and reports the wrench the commands really produce (for anti-windup).
ThrusterOutput drive_thrusters(const ThrusterAllocator& allocator, const Vector6d& wrench,
                               const ThrusterSettings& settings, const ThrusterArray& previous, double dt);

#endif  // SUB_CONTROL_ALLOCATOR_HPP_
