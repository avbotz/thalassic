#include "sub_control/thrusters.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace sub_control {

namespace {

// The most important first. Roll is last, as the hull rights itself.
constexpr std::array<int, NUM_DOF> AXIS_PRIORITY{Z, YAW, PITCH, X, Y, ROLL};
constexpr double UNCONTROLLABLE_WEIGHT = 1e-6;
constexpr double HIGHEST_THRUST_COST = 1e9;
constexpr int COST_BISECTIONS = 20;

// std::clamp would let NaN through.
double share(double value) { return std::isnan(value) ? 0.0 : std::clamp(value, 0.0, 1.0); }

struct Plan {
    ThrusterArray force{};
    ThrusterArray command{};
    double current{0.0};
};

class Planner {
   public:
    Planner(const ThrusterAllocator& allocator, const Vector6d& wrench, const ThrusterSettings& settings)
        : allocator_(allocator), wrench_(wrench), settings_(settings), power_(share(settings.power_limit)) {
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            health_[t] = share(settings.health[t]);
            lower_[t] = health_[t] * settings.curve.force(-power_, false);
            upper_[t] = health_[t] * settings.curve.force(power_, false);
        }
    }

    Plan plan(double thrust_cost) const {
        Plan plan;
        plan.force = allocator_.allocate(wrench_, lower_, upper_, settings_.axis_weights, thrust_cost);
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            if (health_[t] > 0.0) {
                plan.command[t] = std::clamp(settings_.curve.command(plan.force[t] / health_[t], settings_.reversed[t]),
                                             -power_, power_);
            }
            plan.current += ThrusterCurve::current(plan.command[t], settings_.reversed[t]);
        }
        return plan;
    }

    Plan plan_within_current_limit() const {
        Plan best;
        double over = std::log10(ThrusterAllocator::LEAST_THRUST_COST);
        double fits = std::log10(HIGHEST_THRUST_COST);
        for (int i = 0; i < COST_BISECTIONS && settings_.current_limit > 0.0; ++i) {
            const double middle = 0.5 * (over + fits);
            const Plan candidate = plan(std::pow(10.0, middle));
            if (candidate.current <= settings_.current_limit) {
                fits = middle;
                best = candidate;
            } else {
                over = middle;
            }
        }
        return best;
    }

    bool at_limit(double force, int thruster) const {
        const double margin = 1e-6 * (1.0 + settings_.curve.force(power_, false));
        return force >= upper_[thruster] - margin || force <= lower_[thruster] + margin;
    }

    double power() const { return power_; }
    const ThrusterArray& health() const { return health_; }

   private:
    const ThrusterAllocator& allocator_;
    const Vector6d& wrench_;
    const ThrusterSettings& settings_;
    double power_;
    ThrusterArray health_{};
    ThrusterArray lower_{};
    ThrusterArray upper_{};
};

}

ThrusterOutput drive_thrusters(const ThrusterAllocator& allocator, const Vector6d& wrench,
                               const ThrusterSettings& settings, const ThrusterArray& previous, double dt) {
    const Planner planner(allocator, wrench, settings);
    Plan plan = planner.plan(ThrusterAllocator::LEAST_THRUST_COST);
    ThrusterOutput out;
    out.current_limited = !(plan.current <= settings.current_limit);
    if (out.current_limited) {
        plan = planner.plan_within_current_limit();
    }
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        if (planner.health()[t] <= 0.0) {
            continue;
        }
        double command = plan.command[t];
        if (settings.max_command_rate > 0.0 && dt > 0.0) {
            const double step = settings.max_command_rate * dt;
            command = std::clamp(std::clamp(command, previous[t] - step, previous[t] + step), -planner.power(),
                                 planner.power());
        }
        out.command[t] = command;
        out.force[t] = planner.health()[t] * settings.curve.force(command, settings.reversed[t]);
        out.current += ThrusterCurve::current(command, settings.reversed[t]);
        out.saturated[t] = command != plan.command[t] || planner.at_limit(plan.force[t], t);
    }
    out.achieved = allocator.wrench_from_forces(out.force);
    return out;
}

void Thrusters::set_layout(const ThrusterGeometries& thrusters, const Eigen::Vector3d& center_of_gravity) {
    allocator_ = ThrusterAllocator(thrusters, center_of_gravity);
    work_around_failures();
}

void Thrusters::set_settings(const ThrusterSettings& settings) {
    settings_ = settings;
    work_around_failures();
}

void Thrusters::work_around_failures() {
    ThrusterFlags usable{};
    std::ranges::transform(settings_.health, usable.begin(), [](double health) { return health > 0.0; });
    controllable_ = allocator_.controllable_axes(usable, AXIS_PRIORITY);
    moves_straight_ = allocator_.moves_straight(usable);
    effective_ = settings_;
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (!controllable_[axis]) {
            effective_.axis_weights[axis] = UNCONTROLLABLE_WEIGHT;
        }
    }
}

const ThrusterOutput& Thrusters::drive(const Vector6d& wrench, double dt) {
    wrench_ = wrench;
    output_ = drive_thrusters(allocator_, wrench, effective_, output_.command, dt);
    return output_;
}

void Thrusters::stop() {
    wrench_.setZero();
    output_ = {};
}

}
