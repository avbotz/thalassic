#include "sub_control/allocator.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace sub_control {

namespace {

// Into [0, 1], NaN as 0 (off): std::clamp would pass it through to the bounds and force.
double unit_fraction(double value) { return std::isnan(value) ? 0.0 : std::clamp(value, 0.0, 1.0); }

}  // namespace

ThrusterAllocator::ThrusterAllocator(const ThrusterGeometries& thrusters, const Eigen::Vector3d& center_of_gravity) {
    for (int i = 0; i < NUM_THRUSTERS; ++i) {
        const Eigen::Vector3d axis = thrusters[i].direction.normalized();
        const Eigen::Vector3d r = thrusters[i].position - center_of_gravity;
        b_.block<3, 1>(0, i) = axis;
        b_.block<3, 1>(3, i) = r.cross(axis);
    }
    control_b_ = b_;
    for (int i = 0; i < NUM_THRUSTERS; ++i) {
        if (std::fabs(b_(Z, i)) < 0.1) {
            control_b_(ROLL, i) = 0.0;
            control_b_(PITCH, i) = 0.0;
        }
    }
}

Vector6d ThrusterAllocator::wrench_from_forces(const ThrusterArray& forces) const {
    return b_ * Eigen::Map<const Eigen::Matrix<double, NUM_THRUSTERS, 1>>(forces.data());
}

ThrusterArray ThrusterAllocator::allocate(const Vector6d& wrench, const ThrusterArray& lower,
                                          const ThrusterArray& upper, const Vector6d& axis_weights,
                                          double thrust_cost) const {
    const Forces first = solve(wrench, lower, upper, axis_weights, thrust_cost);
    // The verticals make up for the roll and pitch that the level thrusters turn out to give.
    const Forces f = solve(wrench - (b_ - control_b_) * first, lower, upper, axis_weights, thrust_cost);
    ThrusterArray result{};
    Eigen::Map<Forces>(result.data()) = f;
    return result;
}

ThrusterAllocator::Forces ThrusterAllocator::solve(const Vector6d& wrench, const ThrusterArray& lower,
                                                   const ThrusterArray& upper, const Vector6d& axis_weights,
                                                   double thrust_cost) const {
    using Hessian = Eigen::Matrix<double, NUM_THRUSTERS, NUM_THRUSTERS>;

    Eigen::Matrix<double, NUM_DOF, NUM_THRUSTERS> weighted_b;
    Vector6d weighted_wrench;
    for (int d = 0; d < NUM_DOF; ++d) {
        const double w = std::max(axis_weights[d], 1e-6);
        weighted_wrench(d) = w * wrench[d];
        weighted_b.row(d) = w * control_b_.row(d);
    }
    // Minimize 0.5 f'Hf - g'f subject to lower <= f <= upper.
    const Hessian H = weighted_b.transpose() * weighted_b + thrust_cost * Hessian::Identity();
    const Forces g = weighted_b.transpose() * weighted_wrench;

    // Primal active-set method: every iterate is feasible; each pass pins a thruster at the bound it ran into or
    // frees the one whose bound costs the most.
    enum class Bound { FREE, LOWER, UPPER, FIXED };
    std::array<Bound, NUM_THRUSTERS> state{};
    Forces f;
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        f(t) = std::clamp(0.0, lower[t], upper[t]);
        state[t] = (upper[t] - lower[t] <= 1e-9) ? Bound::FIXED : Bound::FREE;
    }

    const double tolerance = 1e-9 * (1.0 + g.cwiseAbs().maxCoeff());
    for (int pass = 0; pass < 4 * NUM_THRUSTERS; ++pass) {
        // Optimum over the free thrusters; pinned rows become identity rows that keep their current value.
        Hessian K = H;
        Forces pinned = f;
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            if (state[t] == Bound::FREE) {
                pinned(t) = 0.0;
            }
        }
        Forces rhs = g - H * pinned;
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            if (state[t] != Bound::FREE) {
                K.row(t).setZero();
                K.col(t).setZero();
                K(t, t) = 1.0;
                rhs(t) = f(t);
            }
        }
        const Forces target = K.ldlt().solve(rhs);

        // Walk toward it, stopping at the first bound in the way.
        double step = 1.0;
        int blocking = -1;
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            if (state[t] != Bound::FREE || target(t) == f(t)) {
                continue;
            }
            const double bound = target(t) > upper[t] ? upper[t] : target(t) < lower[t] ? lower[t] : target(t);
            const double fraction = (bound - f(t)) / (target(t) - f(t));
            if (bound != target(t) && fraction < step) {
                step = fraction;
                blocking = t;
            }
        }
        f += step * (target - f);
        if (blocking >= 0) {
            const bool at_upper = target(blocking) > upper[blocking];
            f(blocking) = at_upper ? upper[blocking] : lower[blocking];
            state[blocking] = at_upper ? Bound::UPPER : Bound::LOWER;
            continue;
        }

        // Optimal for this pinned set: release the bound that most blocks a better solution, or stop if none does.
        const Forces gradient = H * f - g;
        int release = -1;
        double worst = tolerance;
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            const double pressure = state[t] == Bound::LOWER   ? -gradient(t)
                                    : state[t] == Bound::UPPER ? gradient(t)
                                                               : 0.0;
            if (pressure > worst) {
                worst = pressure;
                release = t;
            }
        }
        if (release < 0) {
            break;
        }
        state[release] = Bound::FREE;
    }
    return f;
}

bool ThrusterAllocator::moves_straight(const std::array<bool, NUM_THRUSTERS>& usable) const {
    ThrusterArray lower{};
    ThrusterArray upper{};
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        lower[t] = usable[t] ? -1.0 : 0.0;
        upper[t] = -lower[t];
    }
    // Nothing is given for what an axis loses to its neighbour.
    for (const int axis : {X, Y}) {
        Vector6d weights = Vector6d::Ones();
        weights[axis == X ? Y : X] = 1e-6;
        const Vector6d push = wrench_from_forces(allocate(0.1 * Vector6d::Unit(axis), lower, upper, weights));
        if (std::fabs(push[axis]) > 0.05 && std::fabs(push[axis == X ? Y : X]) > 0.5 * std::fabs(push[axis])) {
            return false;
        }
    }
    return true;
}

AxisFlags ThrusterAllocator::controllable_axes(const std::array<bool, NUM_THRUSTERS>& usable,
                                               const std::array<int, NUM_DOF>& priority) const {
    // Gram-Schmidt over the rows of B restricted to the usable thrusters, in priority order.
    constexpr double DEPENDENT = 1e-3;

    Eigen::Matrix<double, NUM_DOF, NUM_THRUSTERS> rows = control_b_;
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        if (!usable[t]) {
            rows.col(t).setZero();
        }
    }

    AxisFlags controllable{};
    std::array<Eigen::Matrix<double, 1, NUM_THRUSTERS>, NUM_DOF> basis;
    int kept = 0;
    for (const int axis : priority) {
        const double full = control_b_.row(axis).norm();
        Eigen::Matrix<double, 1, NUM_THRUSTERS> residual = rows.row(axis);
        for (int k = 0; k < kept; ++k) {
            residual -= residual.dot(basis[k]) * basis[k];
        }
        if (full > 0.0 && residual.norm() > DEPENDENT * full) {
            basis[kept++] = residual.normalized();
            controllable[axis] = true;
        }
    }
    return controllable;
}

ThrusterOutput drive_thrusters(const ThrusterAllocator& allocator, const Vector6d& wrench,
                               const ThrusterSettings& settings, const ThrusterArray& previous, double dt) {
    const double power = unit_fraction(settings.power_limit);
    // The same range either way round: see thruster_command().
    const double reverse_limit = norm_to_force(-power);
    const double forward_limit = norm_to_force(power);

    ThrusterArray health{};
    ThrusterArray lower{};
    ThrusterArray upper{};
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        health[t] = unit_fraction(settings.health[t]);
        lower[t] = health[t] * reverse_limit;
        upper[t] = health[t] * forward_limit;
    }

    // The forces, their commands and what those draw at a cost of thrust.
    struct Plan {
        ThrusterArray force{};
        ThrusterArray command{};
        double current{0.0};
    };
    const auto plan = [&](double thrust_cost) {
        Plan p;
        p.force = allocator.allocate(wrench, lower, upper, settings.axis_weights, thrust_cost);
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            if (health[t] > 0.0) {  // failed: commanded off
                // A weakened thruster needs a bigger command for the same force.
                p.command[t] =
                    std::clamp(thruster_command(p.force[t] / health[t], settings.reversed[t]), -power, power);
            }
            p.current += thruster_current(p.command[t], settings.reversed[t]);
        }
        return p;
    };

    ThrusterOutput out;
    Plan planned = plan(ThrusterAllocator::LEAST_THRUST_COST);
    if (!(planned.current <= settings.current_limit)) {
        // The least cost of thrust that fits, by its exponent. At the high end nothing is worth any thrust.
        out.current_limited = true;
        double over = std::log10(ThrusterAllocator::LEAST_THRUST_COST);
        double fits = 9.0;
        planned = Plan{};
        for (int i = 0; i < 20 && settings.current_limit > 0.0; ++i) {
            const double middle = 0.5 * (over + fits);
            const Plan candidate = plan(std::pow(10.0, middle));
            if (candidate.current <= settings.current_limit) {
                fits = middle;
                planned = candidate;
            } else {
                over = middle;
            }
        }
    }

    const double margin = 1e-6 * (1.0 + forward_limit);
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        if (health[t] <= 0.0) {
            continue;
        }
        double command = planned.command[t];
        bool limited = false;
        if (settings.max_command_rate > 0.0 && dt > 0.0) {
            const double step = settings.max_command_rate * dt;
            // Cap the slewed command too: `previous` can exceed a just-lowered power limit.
            const double slewed =
                std::clamp(std::clamp(command, previous[t] - step, previous[t] + step), -power, power);
            limited = slewed != command;
            command = slewed;
        }
        out.command[t] = command;
        out.force[t] = health[t] * thruster_force(command, settings.reversed[t]);
        out.current += thruster_current(command, settings.reversed[t]);
        out.saturated[t] = limited || planned.force[t] >= upper[t] - margin || planned.force[t] <= lower[t] + margin;
    }
    out.achieved = allocator.wrench_from_forces(out.force);
    return out;
}

}  // namespace sub_control
