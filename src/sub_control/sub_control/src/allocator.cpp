#include "sub_control/allocator.hpp"

#include <array>
#include <cmath>

#include <eiquadprog/eiquadprog-fast.hpp>

namespace sub_control {

namespace {

constexpr double LEAST_AXIS_WEIGHT = 1e-6;
constexpr double MAX_HORIZONTAL_Z_PUSH = 0.1;
constexpr double DEPENDENT_ROW_SHARE = 1e-3;

using Forces = Eigen::Matrix<double, NUM_THRUSTERS, 1>;
using Hessian = Eigen::Matrix<double, NUM_THRUSTERS, NUM_THRUSTERS>;

}

ThrusterAllocator::ThrusterAllocator(const ThrusterGeometries& thrusters, const Eigen::Vector3d& center_of_gravity) {
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        const Eigen::Vector3d push = thrusters[t].direction.normalized();
        b_.col(t) << push, (thrusters[t].position - center_of_gravity).cross(push);
        b_tilting_by_verticals_.col(t) = b_.col(t);
        if (std::fabs(push.z()) < MAX_HORIZONTAL_Z_PUSH) {
            b_tilting_by_verticals_.block<2, 1>(ROLL, t).setZero();
        }
    }
}

Vector6d ThrusterAllocator::wrench_from_forces(const ThrusterArray& forces) const {
    return b_ * Eigen::Map<const Forces>(forces.data());
}

ThrusterArray ThrusterAllocator::allocate(const Vector6d& wrench, const ThrusterArray& lower,
                                          const ThrusterArray& upper, const Vector6d& axis_weights,
                                          double thrust_cost) const {
    const Forces first = solve(wrench, lower, upper, axis_weights, thrust_cost);
    ThrusterArray forces{};
    Eigen::Map<Forces>(forces.data()) =
        solve(wrench - (b_ - b_tilting_by_verticals_) * first, lower, upper, axis_weights, thrust_cost);
    return forces;
}

Forces ThrusterAllocator::solve(const Vector6d& wrench, const ThrusterArray& lower, const ThrusterArray& upper,
                                const Vector6d& axis_weights, double thrust_cost) const {
    const Vector6d weights = axis_weights.cwiseMax(LEAST_AXIS_WEIGHT);
    const Vector6d weighted_wrench = weights.cwiseProduct(wrench);
    const Effectiveness weighted_b = weights.asDiagonal() * b_tilting_by_verticals_;
    const Hessian hessian = weighted_b.transpose() * weighted_b + thrust_cost * Hessian::Identity();
    const Forces gradient = weighted_b.transpose() * weighted_wrench;
    const Eigen::Map<const Forces> low(lower.data());
    const Eigen::Map<const Forces> high(upper.data());
    Eigen::MatrixXd within(2 * NUM_THRUSTERS, NUM_THRUSTERS);
    within << Hessian::Identity(), -Hessian::Identity();
    Eigen::VectorXd bounds(2 * NUM_THRUSTERS);
    bounds << -low, high;

    // Minimizes f'Hf / 2 - g'f for within * f + bounds >= 0.
    eiquadprog::solvers::EiquadprogFast solver;
    solver.reset(NUM_THRUSTERS, 0, 2 * NUM_THRUSTERS);
    Eigen::VectorXd forces(NUM_THRUSTERS);
    solver.solve_quadprog(hessian, -gradient, Eigen::MatrixXd(0, NUM_THRUSTERS), Eigen::VectorXd(0), within, bounds,
                          forces);
    return forces.cwiseMax(low).cwiseMin(high);
}

bool ThrusterAllocator::moves_straight(const ThrusterFlags& usable) const {
    ThrusterArray lower{};
    ThrusterArray upper{};
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        lower[t] = usable[t] ? -1.0 : 0.0;
        upper[t] = -lower[t];
    }
    const auto strays = [&](Axis axis, Axis neighbour) {
        Vector6d weights = Vector6d::Ones();
        weights[neighbour] = LEAST_AXIS_WEIGHT;
        const Vector6d push = wrench_from_forces(allocate(0.1 * Vector6d::Unit(axis), lower, upper, weights));
        return std::fabs(push[axis]) > 0.05 && std::fabs(push[neighbour]) > 0.5 * std::fabs(push[axis]);
    };
    return !strays(X, Y) && !strays(Y, X);
}

AxisFlags ThrusterAllocator::controllable_axes(const ThrusterFlags& usable,
                                               const std::array<int, NUM_DOF>& priority) const {
    using Row = Eigen::Matrix<double, 1, NUM_THRUSTERS>;
    Effectiveness rows = b_tilting_by_verticals_;
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        if (!usable[t]) {
            rows.col(t).setZero();
        }
    }
    AxisFlags controllable{};
    std::array<Row, NUM_DOF> basis;
    int kept = 0;
    for (const int axis : priority) {
        const double full = b_tilting_by_verticals_.row(axis).norm();
        Row residual = rows.row(axis);
        for (int k = 0; k < kept; ++k) {
            residual -= residual.dot(basis[k]) * basis[k];
        }
        if (full > 0.0 && residual.norm() > DEPENDENT_ROW_SHARE * full) {
            basis[kept++] = residual.normalized();
            controllable[axis] = true;
        }
    }
    return controllable;
}

}
