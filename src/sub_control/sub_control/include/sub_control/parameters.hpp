#pragma once

#include "sub_control/controller.hpp"
#include "sub_control/reference_generator.hpp"
#include "sub_control/sub_control_parameters.hpp"
#include "sub_control/thrusters.hpp"

namespace sub_control {

VehicleModel vehicle_model(const Params& params);
ControlGains control_gains(const Params& params);
ReferenceLimits reference_limits(const Params& params);
ThrusterGeometries thruster_geometries(const Params& params);
ThrusterSettings thruster_settings(const Params& params);

}
