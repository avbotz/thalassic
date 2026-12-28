#include "sub_control/allocator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace sub_control {

namespace {

constexpr double LEAST_AXIS_WEIGHT = 1e-6;
constexpr double LEVEL_PUSH = 0.1;      // a thruster with less of its push along z is a horizontal
constexpr double DEPENDENT_ROW = 1e-3;  // left of a row of B that others make up, as a share of it

using Forces = Eigen::Matrix<double, NUM_THRUSTERS, 1>;
using Hessian = Eigen::Matrix<double, NUM_THRUSTERS, NUM_THRUSTERS>;

// Minimizes f'Hf / 2 - g'f for lower <= f <= upper with a primal active-set method.
class BoundedMinimum {
   public:
    BoundedMinimum(const Hessian& hessian, const Forces& gradient, const ThrusterArray& lower,
                   const ThrusterArray& upper)
        : h_(hessian), g_(gradient), lower_(lower), upper_(upper) {
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            f_(t) = std::clamp(0.0, lower[t], upper[t]);
            state_[t] = upper[t] - lower[t] <= 1e-9 ? Bound::FIXED : Bound::FREE;
        }
    }

    Forces solve() {
        for (int pass = 0; pass < 4 * NUM_THRUSTERS; ++pass) {
            if (reached(optimum_of_the_free()) && !free_the_costliest()) {
                break;
            }
        }
        return f_;
    }

   private:
    enum class Bound { FREE, LOWER, UPPER, FIXED };

    Forces optimum_of_the_free() const {
        Hessian k = h_;
        Forces pinned = f_;
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            if (state_[t] == Bound::FREE) {
                pinned(t) = 0.0;
            }
        }
        Forces rhs = g_ - h_ * pinned;
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            if (state_[t] != Bound::FREE) {
                k.row(t).setZero();
                k.col(t).setZero();
                k(t, t) = 1.0;
                rhs(t) = f_(t);
            }
        }
        return k.ldlt().solve(rhs);
    }

    bool reached(const Forces& target) {
        double step = 1.0;
        std::optional<int> blocking;
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            if (state_[t] != Bound::FREE || target(t) == f_(t)) {
                continue;
            }
            const double allowed = std::clamp(target(t), lower_[t], upper_[t]);
            const double fraction = (allowed - f_(t)) / (target(t) - f_(t));
            if (allowed != target(t) && fraction < step) {
                step = fraction;
                blocking = t;
            }
        }
        f_ += step * (target - f_);
        if (!blocking) {
            return true;
        }
        const bool at_upper = target(*blocking) > upper_[*blocking];
        f_(*blocking) = at_upper ? upper_[*blocking] : lower_[*blocking];
        state_[*blocking] = at_upper ? Bound::UPPER : Bound::LOWER;
        return false;
    }

    bool free_the_costliest() {
        const Forces slope = h_ * f_ - g_;
        double worst = 1e-9 * (1.0 + g_.cwiseAbs().maxCoeff());
        std::optional<int> costliest;
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            const double cost = state_[t] == Bound::LOWER ? -slope(t) : state_[t] == Bound::UPPER ? slope(t) : 0.0;
            if (cost > worst) {
                worst = cost;
                costliest = t;
            }
        }
        if (costliest) {
            state_[*costliest] = Bound::FREE;
        }
        return costliest.has_value();
    }

    const Hessian& h_;
    const Forces& g_;
    const ThrusterArray& lower_;
    const ThrusterArray& upper_;
    Forces f_;
    std::array<Bound, NUM_THRUSTERS> state_{};
};

}

ThrusterAllocator::ThrusterAllocator(const ThrusterGeometries& thrusters, const Eigen::Vector3d& center_of_gravity) {
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        const Eigen::Vector3d push = thrusters[t].direction.normalized();
        b_.block<3, 1>(0, t) = push;
        b_.block<3, 1>(3, t) = (thrusters[t].position - center_of_gravity).cross(push);
    }
    control_b_ = b_;
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        if (std::fabs(b_(Z, t)) < LEVEL_PUSH) {
            control_b_(ROLL, t) = 0.0;
            control_b_(PITCH, t) = 0.0;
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
        solve(wrench - (b_ - control_b_) * first, lower, upper, axis_weights, thrust_cost);
    return forces;
}

Forces ThrusterAllocator::solve(const Vector6d& wrench, const ThrusterArray& lower, const ThrusterArray& upper,
                                const Vector6d& axis_weights, double thrust_cost) const {
    Effectiveness weighted_b;
    Vector6d weighted_wrench;
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        const double weight = std::max(axis_weights[axis], LEAST_AXIS_WEIGHT);
        weighted_wrench(axis) = weight * wrench[axis];
        weighted_b.row(axis) = weight * control_b_.row(axis);
    }
    const Hessian hessian = weighted_b.transpose() * weighted_b + thrust_cost * Hessian::Identity();
    const Forces gradient = weighted_b.transpose() * weighted_wrench;
    return BoundedMinimum(hessian, gradient, lower, upper).solve();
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
    Effectiveness rows = control_b_;
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        if (!usable[t]) {
            rows.col(t).setZero();
        }
    }
    // Gram-Schmidt
    AxisFlags controllable{};
    std::array<Row, NUM_DOF> basis;
    int kept = 0;
    for (const int axis : priority) {
        const double full = control_b_.row(axis).norm();
        Row residual = rows.row(axis);
        for (int k = 0; k < kept; ++k) {
            residual -= residual.dot(basis[k]) * basis[k];
        }
        if (full > 0.0 && residual.norm() > DEPENDENT_ROW * full) {
            basis[kept++] = residual.normalized();
            controllable[axis] = true;
        }
    }
    return controllable;
}

}
