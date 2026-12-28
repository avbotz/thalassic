#pragma once

#include <array>

#include <Eigen/Dense>

namespace sub_control {

inline constexpr int NUM_DOF = 6;

enum Axis { X, Y, Z, ROLL, PITCH, YAW };

using Vector6d = Eigen::Matrix<double, NUM_DOF, 1>;
using AxisFlags = std::array<bool, NUM_DOF>;

}
