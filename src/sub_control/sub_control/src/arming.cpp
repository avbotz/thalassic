#include "sub_control/arming.hpp"

#include <algorithm>
#include <format>
#include <limits>

namespace sub_control {

namespace {

constexpr double NEVER = std::numeric_limits<double>::infinity();

}

double message_age(const std::optional<double>& stamp, double now, double max_lead) {
    if (!stamp || now - *stamp < -max_lead) {
        return NEVER;
    }
    return std::max(now - *stamp, 0.0);
}

std::vector<std::string> arming_blockers(const ArmingInputs& inputs, const ArmingLimits& limits) {
    std::vector<std::string> blockers;
    if (limits.require_kill_cycle && !inputs.kill_cycle_seen) {
        blockers.emplace_back(
            "the kill switch was already released when sub_control started: engage it and release it again");
    }
    const auto check_age = [&blockers](const char* what, double age, double limit) {
        if (age == NEVER) {
            blockers.push_back(std::format("no {}", what));
        } else if (age > limit) {
            blockers.push_back(std::format("{} is {:.1f} s old (limit {:.1f} s)", what, age, limit));
        }
    };
    check_age("state estimate (odometry/filtered)", inputs.state_age, limits.state_timeout);
    check_age("IMU (imu/data)", inputs.imu_age, limits.imu_timeout);
    if (inputs.depth_age > limits.depth_timeout) {
        check_age("depth (odometry/depth)", inputs.depth_age, limits.depth_timeout);
    } else if (inputs.z_variance > limits.z_variance_max) {
        blockers.push_back(
            std::format("depth: the state estimate does not take it up (z variance {:.3g} m^2, limit {:.3g})",
                        inputs.z_variance, limits.z_variance_max));
    }
    return blockers;
}

}
