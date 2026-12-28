#include "sub_control/controller.hpp"

#include "sub_control/rotations.hpp"

#include <algorithm>
#include <cmath>

namespace sub_control {

namespace {

constexpr double MAX_LINEAR_INTEGRAL = 1.0;   // [m/s^2]
constexpr double MAX_ANGULAR_INTEGRAL = 6.0;  // [rad/s^2]
constexpr double ANTI_WINDUP_RATE = 5.0;
// Of the reference, at which half of the error is integrated: under way it is mostly drag.
constexpr double SLOW_SPEED = 0.1;  // [m/s]
constexpr double SLOW_RATE = 0.3;   // [rad/s]

double integrated_share(double speed, double slow) { return 1.0 / (1.0 + (speed / slow) * (speed / slow)); }

double shed(double integral, double step) {
    return integral * step >= 0.0 ? integral
                                  : std::copysign(std::max(std::fabs(integral) - std::fabs(step), 0.0), integral);
}

}

Vector6d VehicleState::pose() const {
    Vector6d pose;
    pose << position, rpy_from_quaternion(orientation);
    return pose;
}

Vector6d VehicleModel::inertias() const {
    Vector6d inertias;
    inertias << mass, inertia;
    return inertias;
}

Vector6d VehicleModel::drag(const Vector6d& velocity) const {
    return linear_drag.cwiseProduct(velocity) + quadratic_drag.cwiseProduct(velocity.cwiseAbs()).cwiseProduct(velocity);
}

Vector6d VehicleModel::restoring(const Eigen::Quaterniond& attitude) const {
    const Eigen::Matrix3d body_to_world = attitude.toRotationMatrix();
    const auto world_to_body = body_to_world.transpose();
    Vector6d wrench;
    wrench.head<3>() = world_to_body * Eigen::Vector3d(0.0, 0.0, net_buoyancy);
    wrench.tail<3>() =
        (center_of_buoyancy - center_of_gravity).cross(world_to_body * Eigen::Vector3d(0.0, 0.0, buoyancy));
    return wrench;
}

void MotionController::reset() {
    integral_world_.setZero();
    integral_body_rotation_.setZero();
    command_.setZero();
}

void MotionController::rotate_world(double yaw) {
    integral_world_ = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) * integral_world_;
    clamp_integrals();
}

void MotionController::clamp_integrals() {
    integral_world_ = integral_world_.cwiseMax(-MAX_LINEAR_INTEGRAL).cwiseMin(MAX_LINEAR_INTEGRAL);
    integral_body_rotation_ = integral_body_rotation_.cwiseMax(-MAX_ANGULAR_INTEGRAL).cwiseMin(MAX_ANGULAR_INTEGRAL);
}

Vector6d MotionController::integral() const {
    Vector6d integral;
    integral << body_to_world_.transpose() * integral_world_, integral_body_rotation_;
    return integral;
}

MotionController::BodyReference MotionController::in_body(const VehicleState& state,
                                                          const ControlReference& reference) const {
    const auto world_to_body = body_to_world_.transpose();
    const Eigen::Vector3d rpy = reference.position.tail<3>();
    const Eigen::Quaterniond attitude = quaternion_from_rpy(rpy);
    const Eigen::Matrix3d reference_to_body = world_to_body * attitude.toRotationMatrix();

    BodyReference body;
    body.velocity << world_to_body * reference.velocity.head<3>(),
        reference_to_body * euler_rates_to_body(rpy, reference.velocity.tail<3>());
    body.acceleration << world_to_body * reference.acceleration.head<3>(),
        reference_to_body * euler_rates_to_body(rpy, reference.acceleration.tail<3>());
    body.position_error << world_to_body * (reference.position.head<3>() - state.position),
        attitude_error(attitude, state.orientation.normalized());
    body.velocity_error << body.velocity.head<3>() - state.linear_velocity,
        body.velocity.tail<3>() - state.angular_velocity;
    return body;
}

Vector6d MotionController::update(const VehicleState& state, const ControlReference& reference,
                                  const AxisFeedback& feedback, double dt) {
    body_to_world_ = state.orientation.normalized().toRotationMatrix();
    feedback_ = feedback;
    const BodyReference body = in_body(state, reference);

    const Vector6d integral = this->integral();
    Vector6d acceleration = body.acceleration;
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (feedback[axis] == Feedback::FULL) {
            acceleration[axis] +=
                gains_.kp[axis] * body.position_error[axis] + gains_.kd[axis] * body.velocity_error[axis];
        }
        if (feedback[axis] != Feedback::NONE) {
            acceleration[axis] += integral[axis];
        }
    }
    integrate(body, reference.velocity, dt);

    Vector6d wrench = model_.inertias().cwiseProduct(acceleration) + model_.drag(body.velocity);
    wrench.head<3>() -= model_.restoring(state.orientation.normalized()).head<3>();
    wrench.tail<3>() -= model_.restoring(quaternion_from_rpy(reference.position.tail<3>())).tail<3>();
    const Eigen::Vector3d spin = model_.inertia.cwiseProduct(state.angular_velocity);
    wrench.tail<3>() += state.angular_velocity.cross(spin);

    command_ = wrench;
    return wrench;
}

void MotionController::integrate(const BodyReference& reference, const Vector6d& world_velocity, double dt) {
    Vector6d step = Vector6d::Zero();
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (feedback_[axis] != Feedback::FULL) {
            continue;
        }
        const double share = axis >= ROLL ? integrated_share(reference.velocity[axis], SLOW_RATE)
                             : axis == Z  ? integrated_share(world_velocity[Z], SLOW_SPEED)
                                          : integrated_share(world_velocity.head<2>().norm(), SLOW_SPEED);
        step[axis] = gains_.ki[axis] * reference.position_error[axis] * share * dt;
    }
    integral_world_ += body_to_world_ * step.head<3>();
    integral_body_rotation_ += step.tail<3>();
    clamp_integrals();
}

void MotionController::achieved(const Vector6d& wrench, double dt) {
    const Vector6d shortfall = (wrench - command_).cwiseQuotient(model_.inertias());
    Vector6d step = Vector6d::Zero();
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (feedback_[axis] == Feedback::FULL) {
            step[axis] = ANTI_WINDUP_RATE * shortfall[axis] * dt;
        }
    }
    step.head<3>() = body_to_world_ * step.head<3>();
    for (int i = 0; i < 3; ++i) {
        integral_world_[i] = shed(integral_world_[i], step[i]);
        integral_body_rotation_[i] = shed(integral_body_rotation_[i], step[ROLL + i]);
    }
}

}
