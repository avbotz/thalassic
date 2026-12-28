#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>

namespace sub_control {

double wrap_angle(double angle);

// Body to world, for ZYX Euler angles [roll, pitch, yaw].
Eigen::Quaterniond quaternion_from_rpy(const Eigen::Vector3d& rpy);
Eigen::Vector3d rpy_from_quaternion(const Eigen::Quaterniond& q);
double yaw_of(const Eigen::Quaterniond& q);
double yaw_of(const Eigen::Isometry2d& pose);

// Body-frame rotation vector that carries `current` onto `target` by the short way.
Eigen::Vector3d attitude_error(const Eigen::Quaterniond& target, const Eigen::Quaterniond& current);

// Body rates [p, q, r] of ZYX Euler angles that change at `rates`.
Eigen::Vector3d euler_rates_to_body(const Eigen::Vector3d& rpy, const Eigen::Vector3d& rates);

}
