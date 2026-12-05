#ifndef SUB_CONTROL_SAFETY_HPP_
#define SUB_CONTROL_SAFETY_HPP_

#include <optional>
#include <string>
#include <vector>

// Clock seconds. Infinite if no stamp or more than `max_lead` ahead (clock went back, or an unsynced sender clock
// like the DVL's), zero if slightly ahead.
double message_age(const std::optional<double>& stamp, double now, double max_lead);

struct ArmingInputs {
    bool kill_cycle_seen{false};  // the kill switch has been engaged since startup
    double state_age{0.0};        // [s] odometry/filtered
    double imu_age{0.0};          // [s] attitude and rates
    double z_variance{0.0};       // [m^2] in odometry/filtered: small while depth is fused
};

struct ArmingLimits {
    bool require_kill_cycle{true};
    double state_timeout{0.5};
    double attitude_timeout{1.0};
    double z_variance_max{0.07};
};

// Why sub_control may not arm on a kill-switch release (empty if it may). Needs the switch engaged since startup,
// so a stack (re)started released does not drive off. No DVL needed: x/y feedback waits for bottom lock.
std::vector<std::string> arming_blockers(const ArmingInputs& inputs, const ArmingLimits& limits);

#endif  // SUB_CONTROL_SAFETY_HPP_
