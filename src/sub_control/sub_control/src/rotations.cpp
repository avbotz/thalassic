#include "sub_control/rotations.hpp"

#include <cmath>
#include <numbers>

namespace sub_control {

double wrap_angle(double angle) { return std::remainder(angle, 2.0 * std::numbers::pi); }

Eigen::Quaterniond quaternion_from_rpy(const Eigen::Vector3d& rpy) {
    return Eigen::Quaterniond(Eigen::AngleAxisd(rpy.z(), Eigen::Vector3d::UnitZ()) *
                              Eigen::AngleAxisd(rpy.y(), Eigen::Vector3d::UnitY()) *
                              Eigen::AngleAxisd(rpy.x(), Eigen::Vector3d::UnitX()));
}

Eigen::Vector3d rpy_from_quaternion(const Eigen::Quaterniond& q) {
    return q.normalized().toRotationMatrix().canonicalEulerAngles(2, 1, 0).reverse();
}

double yaw_of(const Eigen::Quaterniond& q) { return rpy_from_quaternion(q).z(); }

double yaw_of(const Eigen::Isometry2d& pose) { return Eigen::Rotation2Dd(pose.rotation()).smallestAngle(); }

Eigen::Vector3d attitude_error(const Eigen::Quaterniond& target, const Eigen::Quaterniond& current) {
    const Eigen::AngleAxisd error(current.normalized().conjugate() * target.normalized());
    return error.angle() * error.axis();
}

Eigen::Vector3d euler_rates_to_body(const Eigen::Vector3d& rpy, const Eigen::Vector3d& rates) {
    const double sr = std::sin(rpy.x());
    const double cr = std::cos(rpy.x());
    const double sp = std::sin(rpy.y());
    const double cp = std::cos(rpy.y());
    return {rates.x() - sp * rates.z(), cr * rates.y() + sr * cp * rates.z(), -sr * rates.y() + cr * cp * rates.z()};
}

}
