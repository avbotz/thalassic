#pragma once

#include <string>
#include <vector>

namespace sub_control {

struct ArmingInputs {
    bool kill_cycle_seen{false};
    double state_age{0.0};   // [s]
    double imu_age{0.0};     // [s]
    double z_variance{0.0};  // [m^2]
    double depth_age{0.0};   // [s]
};

struct ArmingLimits {
    bool require_kill_cycle{true};
    double state_timeout{0.5};
    double imu_timeout{1.0};
    double z_variance_max{0.07};
    double depth_timeout{2.0};
};

std::vector<std::string> arming_blockers(const ArmingInputs& inputs, const ArmingLimits& limits);

}
