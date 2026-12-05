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

    // Forces [N] within [lower, upper] minimizing ||W (B f - wrench)||, then ||f||^2 (power) among those.
    // Axis weights should differ by orders of magnitude to act as priorities. Failed: lower == upper == 0.
    ThrusterArray allocate(const Vector6d& wrench, const ThrusterArray& lower, const ThrusterArray& upper,
                           const Vector6d& axis_weights) const;

    // B * forces.
    Vector6d wrench_from_forces(const ThrusterArray& forces) const;

    // Axes the usable thrusters can move independently, taken in `priority` order (most important first):
    // an axis whose row of B depends on rows already kept is uncontrollable.
    AxisFlags controllable_axes(const std::array<bool, NUM_THRUSTERS>& usable,
                                const std::array<int, NUM_DOF>& priority) const;

    const Eigen::Matrix<double, NUM_DOF, NUM_THRUSTERS>& matrix() const { return b_; }

   private:
    Eigen::Matrix<double, NUM_DOF, NUM_THRUSTERS> b_{Eigen::Matrix<double, NUM_DOF, NUM_THRUSTERS>::Zero()};
};

// Max |normalized command| (1260-1740 us to the Basic ESCs); sub_low and sim_thrusters clamp to the same value.
inline constexpr double MAX_POWER_LIMIT = 0.6;

struct ThrusterSettings {
    double power_limit{MAX_POWER_LIMIT};           // max |normalized command|, in [0, MAX_POWER_LIMIT]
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
};

// Allocates `wrench` within each thruster's health-scaled range, converts through the T200 curve, slew-limits
// from `previous`, and reports the wrench the commands really produce (for anti-windup).
ThrusterOutput drive_thrusters(const ThrusterAllocator& allocator, const Vector6d& wrench,
                               const ThrusterSettings& settings, const ThrusterArray& previous, double dt);

#endif  // SUB_CONTROL_ALLOCATOR_HPP_
