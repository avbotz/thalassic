#include "sub_control/parameters.hpp"

#include <vector>

namespace sub_control {

namespace {

constexpr double MAX_COMMAND_RATE = 4.0;

Eigen::Vector3d vector3(const std::vector<double>& v, size_t offset = 0) {
    return {v[offset], v[offset + 1], v[offset + 2]};
}

Vector6d vector6(const std::vector<double>& v) { return Eigen::Map<const Vector6d>(v.data()); }

ShaperLimits shaper_limits(const std::vector<double>& v) { return {v[0], v[1], v[2]}; }

}

VehicleModel vehicle_model(const Params& params) {
    const auto& model = params.model;
    return {.mass = vector3(model.mass),
            .inertia = vector3(model.inertia),
            .net_buoyancy = model.restoring.net_buoyancy,
            .buoyancy = model.restoring.buoyancy,
            .center_of_gravity = vector3(model.restoring.center_of_gravity),
            .center_of_buoyancy = vector3(model.restoring.center_of_buoyancy),
            .linear_drag = vector6(model.drag.linear),
            .quadratic_drag = vector6(model.drag.quadratic)};
}

ControlGains control_gains(const Params& params) {
    const auto& [x, y, z, roll, pitch, yaw] = params.gains;
    return {.kp = Vector6d{{x.kp, y.kp, z.kp, roll.kp, pitch.kp, yaw.kp}},
            .ki = Vector6d{{x.ki, y.ki, z.ki, roll.ki, pitch.ki, yaw.ki}},
            .kd = Vector6d{{x.kd, y.kd, z.kd, roll.kd, pitch.kd, yaw.kd}}};
}

ReferenceLimits reference_limits(const Params& params) {
    const auto& trajectory = params.trajectory;
    return {.horizontal = shaper_limits(trajectory.horizontal),
            .vertical = shaper_limits(trajectory.vertical),
            .roll = shaper_limits(trajectory.roll),
            .pitch = shaper_limits(trajectory.pitch),
            .yaw = shaper_limits(trajectory.yaw)};
}

ThrusterGeometries thruster_geometries(const Params& params) {
    const auto& layout = params.allocation;
    ThrusterGeometries geometries;
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        geometries[t] = {vector3(layout.thruster_positions, 3 * t), vector3(layout.thruster_directions, 3 * t),
                         layout.thruster_reversed[t]};
    }
    return geometries;
}

ThrusterSettings thruster_settings(const Params& params) {
    ThrusterSettings settings{.curve = ThrusterCurve(params.thruster_voltage),
                              .power_limit = params.allocation.power_limit,
                              .current_limit = params.current_limit,
                              .axis_weights = vector6(params.allocation.axis_weights),
                              .max_command_rate = MAX_COMMAND_RATE};
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        settings.health[t] = params.thrusters.thruster_names_map.at(params.thruster_names[t]).health;
        settings.reversed[t] = params.allocation.thruster_reversed[t];
    }
    return settings;
}

}
