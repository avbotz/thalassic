#include "sub_control/rotations.hpp"
#include "sub_control/sub_control.hpp"

#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <tf2_eigen/tf2_eigen.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <string_view>

using diagnostic_msgs::msg::DiagnosticStatus;
using diagnostic_updater::DiagnosticStatusWrapper;

namespace sub_control {

namespace {

constexpr std::array<const char*, NUM_DOF> AXIS_NAMES{"x", "y", "z", "roll", "pitch", "yaw"};
// [m^2/s^2] Small, or depth noise gets into x and y through a degree of pitch.
constexpr double RECKONED_VARIANCE = 0.01;
constexpr double LONGEST_AGE = 1e9;  // [s]

std::string join(const std::vector<std::string>& items, std::string_view separator = ", ") {
    std::string joined;
    for (const std::string& item : items) {
        joined += joined.empty() ? "" : separator;
        joined += item;
    }
    return joined;
}

void put(const Vector6d& from, std::array<double, NUM_DOF>& to) { Eigen::Map<Vector6d>(to.data()) = from; }

}

void SubControl::publish_thrusters(const rclcpp::Time& now) {
    sub_control_interfaces::msg::ThrusterCommand msg;
    msg.header.stamp = now;
    msg.command = thrusters_.output().command;
    thruster_pub_->publish(msg);
}

void SubControl::publish_pose_reset(bool new_run) {
    sub_control_interfaces::msg::PoseReset msg;
    msg.header.stamp = reset_done_.value_or(now());
    msg.header.frame_id = estimate_.odometry().odom_frame;
    msg.count = ++pose_resets_;
    msg.new_run = new_run;
    msg.x = frame_.origin().translation().x();
    msg.y = frame_.origin().translation().y();
    msg.yaw = yaw_of(frame_.origin());
    pose_reset_pub_->publish(msg);
    frame_.announced();
}

void SubControl::publish_expected_velocity(const rclcpp::Time& now) {
    const double gain = params_.ekf_acceleration_gain;
    const VehicleState& state = estimate_.state();
    const ControlReference reference = generator_.reference();
    // The control with which the EKF's model follows the reference.
    const Vector6d control = reference.velocity + reference.acceleration / gain;
    Eigen::Vector3d velocity = state.orientation * state.linear_velocity;
    if (hindrance_.holds()) {
        velocity.head<2>().setZero();
    } else if (generator_.mode(X) != AxisMode::EFFORT) {
        velocity.head<2>() = control.head<2>();
    }
    if (generator_.mode(Z) != AxisMode::EFFORT) {
        velocity.z() = control[Z];
    }
    velocity = state.orientation.conjugate() * velocity;
    // The EKF does not know that a turn moves the body's axes, in which it keeps the velocity.
    velocity -= state.angular_velocity.cross(state.linear_velocity) / gain;

    geometry_msgs::msg::TwistStamped msg;
    msg.header.stamp = now;
    msg.header.frame_id = estimate_.odometry().base_frame;
    tf2::toMsg(velocity, msg.twist.linear);
    expected_velocity_pub_->publish(msg);
}

void SubControl::publish_reckoned_velocity(const rclcpp::Time& now) {
    const Eigen::Vector3d velocity =
        hindrance_.holds() ? Eigen::Vector3d::Zero().eval()
                           : estimate_.state().orientation.conjugate() * generator_.reference().velocity.head<3>();
    geometry_msgs::msg::TwistWithCovarianceStamped msg;
    msg.header.stamp = now;
    msg.header.frame_id = estimate_.odometry().base_frame;
    msg.twist.twist.linear.x = velocity.x();
    msg.twist.twist.linear.y = velocity.y();
    msg.twist.covariance[0] = RECKONED_VARIANCE;
    msg.twist.covariance[7] = RECKONED_VARIANCE;
    reckoned_velocity_pub_->publish(msg);
}

void SubControl::publish_status(const rclcpp::Time& now) {
    sub_control_interfaces::msg::Error error = error_message();
    sub_control_interfaces::msg::ControllerStatus status = status_message();
    error.header.stamp = status.header.stamp = now;
    error.header.frame_id = status.header.frame_id = estimate_.odometry().odom_frame;
    error_pub_->publish(error);
    status_pub_->publish(status);
}

sub_control_interfaces::msg::Error SubControl::error_message() const {
    sub_control_interfaces::msg::Error error;
    error.command_id = acknowledged_.id;
    error.rejected_id = acknowledged_.last_rejected_id;
    error.altitude = generator_.altitude();
    error.xy_measured = estimate_.odometry_fresh() && measured_.xy;
    error.z_measured = estimate_.odometry_fresh() && measured_.z;
    const Vector6d pose = tracked_pose();
    const Vector6d target = generator_.target();
    Vector6d goal = pose;
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        error.mode[axis] = static_cast<std::uint8_t>(generator_.mode(axis));
        if (generator_.mode(axis) == AxisMode::POSITION) {
            goal[axis] = target[axis];
        }
    }
    if (in_run_frame()) {
        const Eigen::Vector3d turn = attitude_error(quaternion_from_rpy(goal.tail<3>()), estimate_.state().orientation);
        for (int i = 0; i < 3; ++i) {
            error.pos_error[i] = goal[i] - pose[i];
            error.att_error[i] = turn[i];
        }
    }
    return error;
}

sub_control_interfaces::msg::ControllerStatus SubControl::status_message() const {
    const ControlReference reference = generator_.reference();
    const ThrusterOutput& output = thrusters_.output();
    sub_control_interfaces::msg::ControllerStatus status;
    status.let_go = armed() && !commanded_;
    put(generator_.target(), status.target);
    put(reference.position, status.reference_position);
    put(reference.velocity, status.reference_velocity);
    put(reference.acceleration, status.reference_acceleration);
    put(thrusters_.wrench(), status.wrench_command);
    put(output.achieved, status.wrench_achieved);
    put(controller_.integral(), status.integral);
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        status.mode[axis] = static_cast<std::uint8_t>(status.let_go ? AxisMode::EFFORT : generator_.mode(axis));
        if (axis >= ROLL) {
            status.target[axis] = wrap_angle(status.target[axis]);
            status.reference_position[axis] = wrap_angle(status.reference_position[axis]);
        }
    }
    status.axis_controllable = thrusters_.controllable();
    status.thruster_force = output.force;
    status.thruster_command = output.command;
    status.thruster_saturated = output.saturated;
    status.thruster_health = thrusters_.settings().health;
    status.thruster_current = output.current;
    status.current_limited = output.current_limited;
    status.altitude = generator_.altitude();
    status.pose_resets = pose_resets_;
    status.killed = killed_;
    status.armed = armed();
    status.failsafe = !failsafe_reason_.empty();
    status.imu_ok = measured_.attitude;
    status.dvl_ok = measured_.xy;
    status.depth_ok = measured_.z;
    status.altitude_ok = estimate_.altitude_fresh();
    status.state_age = std::min(estimate_.odometry_age(), LONGEST_AGE);
    status.command_id = acknowledged_.id;
    status.command_rejected = acknowledged_.rejected;
    return status;
}

void SubControl::log_arming_blockers() {
    RCLCPP_ERROR_THROTTLE(get_logger(), steady_clock_, 5000,
                          "released, but not arming (the thrusters stay off) until:\n  %s",
                          join(arming_blockers_, "\n  ").c_str());
}

void SubControl::log_changes(const Measured& before, const Measured& after) const {
    if (after.xy && !before.xy) {
        RCLCPP_INFO(get_logger(), "x/y velocity measured: x/y feedback on");
    } else if (before.xy && !after.xy) {
        const std::string why =
            estimate_.dvl_heard() ? std::format("the EKF rejects the DVL (x/y velocity variance {:.3g} m^2/s^2)",
                                                estimate_.odometry().xy_velocity_variance)
                                  : std::format("no DVL velocity for {:g} s", params_.safety.dvl.xy_feedback_off_after);
        RCLCPP_WARN(get_logger(), "%s: x/y feedback off, going on by dead reckoning", why.c_str());
    }
    if (after.z && !before.z) {
        RCLCPP_INFO(get_logger(), "z measured: z feedback on");
    } else if (before.z && !after.z) {
        RCLCPP_ERROR(get_logger(), "z variance %.3g m^2 above %.3g (no depth?): z feedback off, floating up",
                     estimate_.odometry().z_variance, params_.safety.depth.z_feedback_off_above);
    }
    if (before.depth_heard && !after.depth_heard) {
        RCLCPP_ERROR(get_logger(), "no odometry/depth: z goes on by the DVL alone, while that lasts");
    } else if (after.depth_heard && !before.depth_heard && before.z) {
        RCLCPP_INFO(get_logger(), "depth is back");
    }
}

void SubControl::log_thruster_changes(const Thrusters& before) const {
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        const double health = thrusters_.settings().health[t];
        const char* const name = params_.thruster_names[t].c_str();
        if (health == before.settings().health[t]) {
            continue;
        }
        if (health < 1.0) {
            RCLCPP_WARN(get_logger(), "thruster %s at %.0f%% health; allocating around it", name, 100.0 * health);
        } else {
            RCLCPP_INFO(get_logger(), "thruster %s healthy", name);
        }
    }
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        const bool controllable = thrusters_.controllable()[axis];
        if (controllable && !before.controllable()[axis]) {
            RCLCPP_INFO(get_logger(), "%s is controllable again", AXIS_NAMES[axis]);
        } else if (!controllable && before.controllable()[axis]) {
            RCLCPP_ERROR(get_logger(),
                         "the working thrusters can no longer move %s independently; leaving it to the hull",
                         AXIS_NAMES[axis]);
        }
    }
    if (before.moves_straight() && !thrusters_.moves_straight()) {
        RCLCPP_ERROR(get_logger(), "the working thrusters only push along a diagonal: x and y are left to the water");
    }
}

void SubControl::diagnose_arming(DiagnosticStatusWrapper& status) {
    if (killed_) {
        status.summary(DiagnosticStatus::OK, "killed");
    } else if (!armed()) {
        status.summary(DiagnosticStatus::ERROR, "released but not armed: " + join(arming_blockers_));
    } else if (!failsafe_reason_.empty()) {
        status.summary(DiagnosticStatus::ERROR, "failsafe, thrusters off: " + failsafe_reason_);
    } else if (phase_ != Phase::RUNNING) {
        status.summary(DiagnosticStatus::OK, "armed, waiting for the EKF's pose reset");
    } else if (!commanded_) {
        status.summary(DiagnosticStatus::OK, "armed, but let go: no thrust until a command asks for motion");
    } else {
        status.summary(DiagnosticStatus::OK, "armed");
    }
    status.add("kill switch engaged since startup", kill_seen_);
}

void SubControl::diagnose_sensors(DiagnosticStatusWrapper& status) {
    const Measured now = estimate_.measured();
    for (const auto& [topic, age] : {std::pair{"odometry/filtered", estimate_.odometry_age()},
                                     {"imu/data", estimate_.imu_age()},
                                     {"dvl/velocity", estimate_.dvl_age()},
                                     {"odometry/depth", estimate_.depth_age()},
                                     {"altitude", estimate_.altitude_age()}}) {
        status.add(std::format("{} age [s]", topic), std::isfinite(age) ? std::format("{:.2f}", age) : "none");
    }
    status.add("x/y velocity variance [m^2/s^2]", std::format("{:.3g}", estimate_.odometry().xy_velocity_variance));
    status.add("z variance [m^2]", std::format("{:.3g}", estimate_.odometry().z_variance));

    std::vector<std::string> missing;
    for (const auto& [there, name] :
         {std::pair{estimate_.odometry_fresh(), "state estimate"}, {now.attitude, "IMU"}, {now.z, "depth"}}) {
        if (!there) {
            missing.emplace_back(name);
        }
    }
    if (!missing.empty()) {
        status.summary(DiagnosticStatus::ERROR, "stale or missing: " + join(missing));
    } else if (!now.depth_heard) {
        status.summary(DiagnosticStatus::ERROR, "no depth (odometry/depth): z goes on by the DVL alone");
    } else if (!now.xy) {
        status.summary(DiagnosticStatus::WARN, "x/y velocity not measured (DVL bottom lock?): dead reckoning");
    } else if (hindrance_.holds()) {
        status.summary(DiagnosticStatus::WARN,
                       "all fresh, but something holds the vehicle: it does not go where it is sent");
    } else {
        status.summary(DiagnosticStatus::OK, "all fresh");
    }
}

void SubControl::diagnose_thrusters(DiagnosticStatusWrapper& status) {
    std::vector<std::string> failed;
    std::vector<std::string> saturated;
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        if (thrusters_.settings().health[t] <= 0.0) {
            failed.push_back(params_.thruster_names[t]);
        }
        if (thrusters_.output().saturated[t]) {
            saturated.push_back(params_.thruster_names[t]);
        }
    }
    std::vector<std::string> lost;
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (!thrusters_.controllable()[axis]) {
            lost.emplace_back(AXIS_NAMES[axis]);
        }
    }
    if (!lost.empty()) {
        status.summary(DiagnosticStatus::ERROR,
                       std::format("cannot control {} (failed: {})", join(lost), join(failed)));
    } else if (!failed.empty()) {
        status.summary(DiagnosticStatus::WARN, std::format("failed: {}; allocating around them", join(failed)));
    } else if (thrusters_.output().current_limited) {
        status.summary(DiagnosticStatus::WARN, std::format("held to {:g} A", thrusters_.settings().current_limit));
    } else if (!saturated.empty()) {
        status.summary(DiagnosticStatus::WARN, "saturated: " + join(saturated));
    } else {
        status.summary(DiagnosticStatus::OK, "ok");
    }
}

}
