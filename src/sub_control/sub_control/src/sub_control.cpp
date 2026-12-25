#include "sub_control/sub_control.hpp"

#include "sub_control/trajectory.hpp"

#include <rmw/types.h>
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <tf2/exceptions.hpp>
#include <tf2/time.hpp>

#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <format>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>

using sub_control_interfaces::msg::MotionSetpoint;
using sub_control_interfaces::msg::PoseReset;

namespace {

constexpr std::array<const char*, NUM_DOF> AXIS_NAMES{"x", "y", "z", "roll", "pitch", "yaw"};
// Axes kept when thrusters fail, most important first; roll last, since the hull rights itself.
constexpr std::array<int, NUM_DOF> AXIS_PRIORITY{Z, YAW, PITCH, X, Y, ROLL};
// An axis the thrusters can no longer move gets (almost) no say in allocation.
constexpr double DROPPED_AXIS_WEIGHT = 1e-6;
// [s] for the EKF to confirm the pose reset at unkill.
constexpr double POSE_RESET_TIMEOUT = 1.0;
// [1/s] As ekf.yaml's acceleration_gains: between DVL velocities the EKF expects v' = gain (control - v).
constexpr double EKF_ACCELERATION_GAIN = 1.0;
// [m^2/s^2] How well the expected velocity stands in for the DVL's: loosely, but enough to keep the EKF sure of x and
// y. Left to grow for half a minute, its doubt let depth noise in through a degree of pitch, and x wandered off by
// metres.
constexpr double RECKONED_VARIANCE = 0.01;
// [s] between refreshes of the run marker.
constexpr double MARK_EVERY = 0.1;
// [s] An IMU reading this far from an odometry message still says what the heading was then.
constexpr double IMU_FRESH = 0.1;
// Of a new reading in heading_offset_, at the EKF's rate: 2 s of them.
constexpr double OFFSET_SHARE = 0.01;
static_assert(sizeof(PublisherId) == RMW_GID_STORAGE_SIZE);

Eigen::Vector3d vector3(const std::vector<double>& v, size_t offset = 0) {
    return {v[offset], v[offset + 1], v[offset + 2]};
}

Vector6d vector6(const std::vector<double>& v) { return Eigen::Map<const Vector6d>(v.data()); }

ShaperLimits shaper_limits(const std::vector<double>& v) { return {v[0], v[1], v[2]}; }

// Checks sub_control_parameters.yaml cannot express: why `params` are invalid, or "" if valid.
std::string invalid_parameters(const sub_control::Params& params) {
    // The observer error goes as (1 - K dt) per cycle: it rings past K dt = 1 and diverges past 2.
    if (std::ranges::any_of(params.observer.bandwidth, [&](double k) { return k >= params.control_rate_hz; })) {
        return std::format("observer.bandwidth must stay below control_rate_hz ({} rad/s)", params.control_rate_hz);
    }
    if (params.max_thruster_voltage < params.thruster_voltage) {
        return std::format("max_thruster_voltage ({} V) is below thruster_voltage ({} V)", params.max_thruster_voltage,
                           params.thruster_voltage);
    }
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        if (vector3(params.allocation.thruster_directions, 3 * t).norm() < 1e-6) {
            return std::format("thruster {} has no direction", t);
        }
    }
    return "";
}

bool finite(const nav_msgs::msg::Odometry& msg) {
    const auto& p = msg.pose.pose;
    const auto& t = msg.twist.twist;
    for (const double v :
         {p.position.x, p.position.y, p.position.z, p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w,
          t.linear.x, t.linear.y, t.linear.z, t.angular.x, t.angular.y, t.angular.z}) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

// [s] since boot, which no clock step changes and another process can compare with.
double uptime() {
    timespec t{};
    clock_gettime(CLOCK_BOOTTIME, &t);
    return static_cast<double>(t.tv_sec) + 1e-9 * static_cast<double>(t.tv_nsec);
}

// One per user, ROS domain and namespace, so that simulations beside each other keep apart.
std::string marker_path(std::string name) {
    std::ranges::replace(name, '/', '.');
    const char* domain = std::getenv("ROS_DOMAIN_ID");
    return std::format("/dev/shm/sub_control{}.{}.{}", name, getuid(), domain != nullptr ? domain : "0");
}

std::string join(const std::vector<std::string>& items, std::string_view separator) {
    std::string joined;
    for (const std::string& item : items) {
        if (!joined.empty()) {
            joined += separator;
        }
        joined += item;
    }
    return joined;
}

}  // namespace

SubControl::SubControl(const rclcpp::NodeOptions& options) : Node("sub_control", options) {
    try {
        param_listener_ =
            std::make_unique<sub_control::ParamListener>(this->get_node_parameters_interface(), this->get_logger());
    } catch (const rclcpp::exceptions::ParameterUninitializedException& e) {
        // Only the gains and the thrusters have no defaults.
        throw std::invalid_argument(std::string(e.what()) +
                                    ". The gains come from a profile in config/control, which may be of an older "
                                    "format, the thruster layout from the vehicle description, and the thrusters' "
                                    "health from config/control/vehicle.yaml; launch sub_control through sub_bringup.");
    }
    const std::string invalid = invalid_parameters(param_listener_->get_params());
    if (!invalid.empty()) {
        throw std::invalid_argument(invalid);
    }
    apply_parameters(param_listener_->get_params());

    marker_ = std::make_unique<RunMarker>(marker_path(this->get_effective_namespace()));
    if (const auto run = marker_->find(uptime(), params_.safety.resume_after_crash)) {
        RCLCPP_ERROR(this->get_logger(), "the last sub_control died while armed: carrying on with its run");
        recovering_ = kill_seen_ = seeded_ = true;
        commanded_ = run->commanded;
        pose_resets_ = run->pose_resets;
        // For odom_callback() to tell whether the EKF is still the same.
        ekf_ = run->ekf;
        state_.position = run->position;
        state_.orientation = quaternion_from_rpy({0.0, 0.0, run->yaw});
        if (std::isfinite(run->heading_offset)) {
            heading_offset_ = run->heading_offset;
        }
    }

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::StaticTransformListener>(*tf_buffer_, this, false);

    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        "odometry/filtered", 10, [this](const nav_msgs::msg::Odometry::SharedPtr msg, const rclcpp::MessageInfo& info) {
            odom_callback(msg, info);
        });
    imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
        "imu/data", rclcpp::SensorDataQoS(), [this](const sensor_msgs::msg::Imu::SharedPtr msg) { imu_callback(msg); });
    dvl_sub_ = this->create_subscription<geometry_msgs::msg::TwistWithCovarianceStamped>(
        "dvl/velocity", rclcpp::SensorDataQoS(),
        [this](const geometry_msgs::msg::TwistWithCovarianceStamped::SharedPtr msg) { dvl_callback(msg); });
    depth_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        "odometry/depth", rclcpp::SensorDataQoS(),
        [this](const nav_msgs::msg::Odometry::SharedPtr msg) { depth_time_ = stamp_of(msg->header); });
    altitude_sub_ = this->create_subscription<sensor_msgs::msg::Range>(
        "altitude", rclcpp::SensorDataQoS(),
        [this](const sensor_msgs::msg::Range::SharedPtr msg) { altitude_callback(msg); });
    kill_sub_ = this->create_subscription<std_msgs::msg::Bool>(
        "kill_switch", rclcpp::QoS(1).transient_local(),
        [this](const std_msgs::msg::Bool::SharedPtr msg) { kill_callback(msg); });

    motion_setpoint_sub_ = this->create_subscription<MotionSetpoint>(
        "motion_setpoint", 10, [this](const MotionSetpoint::SharedPtr msg) { motion_setpoint_callback(msg); });

    thruster_pub_ = this->create_publisher<sub_control_interfaces::msg::ThrusterCommand>("control/thrusters", 10);
    error_pub_ = this->create_publisher<sub_control_interfaces::msg::Error>("control/error", 10);
    status_pub_ = this->create_publisher<sub_control_interfaces::msg::ControllerStatus>("control/status", 10);
    // Latched, so the mission sees the current state whenever it starts.
    armed_pub_ = this->create_publisher<std_msgs::msg::Bool>("control/armed", rclcpp::QoS(1).transient_local());
    pose_reset_pub_ = this->create_publisher<PoseReset>("control/pose_reset", rclcpp::QoS(1).transient_local());
    expected_velocity_pub_ =
        this->create_publisher<geometry_msgs::msg::TwistStamped>("control/expected_velocity", rclcpp::QoS(1));
    reckoned_velocity_pub_ = this->create_publisher<geometry_msgs::msg::TwistWithCovarianceStamped>(
        "control/reckoned_velocity", rclcpp::SensorDataQoS());
    std_msgs::msg::Bool armed;
    armed.data = false;
    armed_pub_->publish(armed);

    set_pose_client_ = this->create_client<robot_localization::srv::SetPose>("set_pose");
    reset_pose_srv_ = this->create_service<std_srvs::srv::Trigger>(
        "~/reset_pose",
        [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
               std::shared_ptr<std_srvs::srv::Trigger::Response> response) { reset_pose_callback(response); });

    control_timer_ =
        this->create_timer(std::chrono::duration<double>(1.0 / params_.control_rate_hz), [this]() { run(); });

    // Callbacks run newest first, so check_parameters() rejects a change before the listener's copy takes it up.
    param_listener_->setUserCallback([this](const sub_control::Params& params) { apply_parameters(params); });
    param_cb_handle_ = this->add_on_set_parameters_callback(
        [this](const std::vector<rclcpp::Parameter>& changes) { return check_parameters(changes); });

    diagnostics_ = std::make_unique<diagnostic_updater::Updater>(this);
    diagnostics_->setHardwareID(this->get_namespace());
    diagnostics_->add("arming", this, &SubControl::diagnose_arming);
    diagnostics_->add("sensors", this, &SubControl::diagnose_sensors);
    diagnostics_->add("thrusters", this, &SubControl::diagnose_thrusters);
}

SubControl::~SubControl() {
    // Only a crash leaves it behind.
    marker_->clear();
}

rcl_interfaces::msg::SetParametersResult SubControl::check_parameters(
    const std::vector<rclcpp::Parameter>& changes) const {
    // Of what invalid_parameters() reads, these can change at runtime.
    sub_control::Params proposed = params_;
    for (const auto& change : changes) {
        if (change.get_name() == "observer.bandwidth" &&
            change.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE_ARRAY) {
            proposed.observer.bandwidth = change.as_double_array();
        } else if (change.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE) {
            if (change.get_name() == "thruster_voltage") {
                proposed.thruster_voltage = change.as_double();
            } else if (change.get_name() == "max_thruster_voltage") {
                proposed.max_thruster_voltage = change.as_double();
            }
        }
    }
    rcl_interfaces::msg::SetParametersResult result;
    result.reason = invalid_parameters(proposed);
    result.successful = result.reason.empty();
    return result;
}

void SubControl::apply_parameters(const sub_control::Params& params) {
    // The layout is read-only, so after startup (params_ starts empty) only a new CG moves the thruster moments.
    const auto& layout = params.allocation;
    const bool geometry_changed = layout.thruster_positions != params_.allocation.thruster_positions ||
                                  layout.thruster_directions != params_.allocation.thruster_directions ||
                                  params.model.restoring.center_of_gravity != params_.model.restoring.center_of_gravity;
    params_ = params;

    model_.mass = vector3(params.model.mass);
    model_.inertia = vector3(params.model.inertia);
    model_.net_buoyancy = params.model.restoring.net_buoyancy;
    model_.buoyancy = params.model.restoring.buoyancy;
    model_.center_of_gravity = vector3(params.model.restoring.center_of_gravity);
    model_.center_of_buoyancy = vector3(params.model.restoring.center_of_buoyancy);
    model_.linear_drag = vector6(params.model.drag.linear);
    model_.quadratic_drag = vector6(params.model.drag.quadratic);

    // Generic: each axis's parameters are a struct type of their own.
    const auto set_axis = [this](Axis axis, const auto& gains) {
        gains_.kp[axis] = gains.kp;
        gains_.ki[axis] = gains.ki;
        gains_.kd[axis] = gains.kd;
        gains_.integral_limit[axis] = gains.integral_limit;
    };
    set_axis(X, params.gains.x);
    set_axis(Y, params.gains.y);
    set_axis(Z, params.gains.z);
    set_axis(ROLL, params.gains.roll);
    set_axis(PITCH, params.gains.pitch);
    set_axis(YAW, params.gains.yaw);
    gains_.anti_windup = params.gains.anti_windup;
    gains_.observer_bandwidth = vector6(params.observer.bandwidth);
    gains_.acceleration_feedforward = params.feedforward.acceleration;
    gains_.drag_feedforward = params.feedforward.drag;
    gains_.restoring_feedforward = params.feedforward.restoring;

    limits_.horizontal = shaper_limits(params.trajectory.horizontal);
    limits_.vertical = shaper_limits(params.trajectory.vertical);
    limits_.roll = shaper_limits(params.trajectory.roll);
    limits_.pitch = shaper_limits(params.trajectory.pitch);
    limits_.yaw = shaper_limits(params.trajectory.yaw);
    limits_.translation_leash = params.trajectory.translation_leash;
    limits_.rotation_leash = params.trajectory.rotation_leash;

    thruster_settings_.power_limit = layout.power_limit;
    thruster_settings_.current_limit = params.current_limit;
    set_thruster_voltage(params.thruster_voltage);
    set_current_voltage(params.max_thruster_voltage);
    thruster_settings_.max_command_rate = layout.max_command_rate;
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        thruster_settings_.reversed[t] = layout.thruster_reversed[t];
    }

    controller_.set_model(model_);
    controller_.set_gains(gains_);
    if (geometry_changed) {
        ThrusterGeometries geometry;
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            geometry[t] = {vector3(layout.thruster_positions, 3 * t),
                           vector3(layout.thruster_directions, 3 * t).normalized(), layout.thruster_reversed[t]};
        }
        allocator_ = ThrusterAllocator(geometry, model_.center_of_gravity);
    }
    update_health();
}

void SubControl::update_health() {
    std::array<bool, NUM_THRUSTERS> usable{};
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        const std::string& name = params_.thruster_names[t];
        const double health = params_.thrusters.thruster_names_map.at(name).health;
        if (health != thruster_settings_.health[t]) {
            if (health < 1.0) {
                RCLCPP_WARN(this->get_logger(), "thruster %s at %.0f%% health; allocating around it", name.c_str(),
                            100.0 * health);
            } else {
                RCLCPP_INFO(this->get_logger(), "thruster %s healthy", name.c_str());
            }
        }
        thruster_settings_.health[t] = health;
        usable[t] = health > 0.0;
    }

    const AxisFlags controllable = allocator_.controllable_axes(usable, AXIS_PRIORITY);
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (controllable[axis] != controllable_[axis]) {
            if (controllable[axis]) {
                RCLCPP_INFO(this->get_logger(), "%s is controllable again", AXIS_NAMES[axis]);
            } else {
                RCLCPP_ERROR(this->get_logger(),
                             "the working thrusters can no longer move %s independently; leaving it to the hull",
                             AXIS_NAMES[axis]);
            }
        }
        thruster_settings_.axis_weights[axis] =
            controllable[axis] ? params_.allocation.axis_weights[axis] : DROPPED_AXIS_WEIGHT;
    }
    controllable_ = controllable;

    const bool straight = allocator_.moves_straight(usable);
    if (!straight && straight_) {
        RCLCPP_ERROR(this->get_logger(),
                     "the working thrusters only push along a diagonal: x and y are left to the water");
    }
    straight_ = straight;
}

void SubControl::odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg, const rclcpp::MessageInfo& info) {
    const auto& p = msg->pose.pose;
    const auto& t = msg->twist.twist;
    const Eigen::Quaterniond orientation(p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z);
    // normalized() leaves a zero quaternion zero, which would read as level at yaw 0.
    if (!finite(*msg) || orientation.norm() < 1e-6) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                             "ignoring odometry with NaN/inf or no orientation in it");
        return;
    }
    odom_frame_ = msg->header.frame_id;
    base_frame_ = msg->child_frame_id;
    VehicleState state = state_;
    state.position = {p.position.x, p.position.y, p.position.z};
    state.orientation = orientation.normalized();
    state.linear_velocity = {t.linear.x, t.linear.y, t.linear.z};
    if (age(imu_rate_time_, this->now()) > params_.safety.imu.rate_from_ekf_after) {
        state.angular_velocity = {t.angular.x, t.angular.y, t.angular.z};
    }
    // Whether the EKF corrects or only predicts x/y and z; unlike the sensor streams, this catches rejected inputs.
    const auto variance = [](double v) { return std::isfinite(v) ? v : std::numeric_limits<double>::infinity(); };
    xy_velocity_variance_ = std::max(variance(msg->twist.covariance[0]), variance(msg->twist.covariance[7]));
    z_variance_ = variance(msg->pose.covariance[14]);
    const rclcpp::Time stamp = stamp_of(msg->header);
    PublisherId ekf{};
    std::ranges::copy(info.get_rmw_message_info().publisher_gid.data, ekf.begin());

    const double imu = imu_heading(stamp);
    if (seeded_ && !rebasing_) {
        std::optional<double> heading;
        if (heading_offset_ && std::isfinite(imu)) {
            heading = imu + *heading_offset_;
        }
        // The first DVL velocity after a gap rightly corrects where the vehicle got to in it, by as much as it was
        // unsure of. How far it drifted since a sub_control that crashed is anybody's guess.
        constexpr double UNKNOWN = std::numeric_limits<double>::infinity();
        const double elapsed = odom_time_ ? (stamp - *odom_time_).seconds() : UNKNOWN;
        const double distance = odom_time_ ? 0.5 + 3.0 * std::sqrt(x_variance_) : UNKNOWN;
        if (const auto shift = frame_shift(state_, state, elapsed, ekf != ekf_, heading, distance)) {
            frame_shift_ = frame_shift_.value_or(Eigen::Isometry2d::Identity()) * *shift;
        }
    }
    if (const double offset = wrap_angle(rpy_from_quaternion(state.orientation).z() - imu);
        std::isfinite(offset) && !frame_shift_ && !rebasing_) {
        // Slowly: an odometry message from just before the EKF took up an IMU that was gone does not count for much.
        heading_offset_ =
            heading_offset_ ? *heading_offset_ + OFFSET_SHARE * wrap_angle(offset - *heading_offset_) : offset;
    }
    ekf_ = ekf;
    state_ = state;
    x_variance_ = variance(msg->pose.covariance[0]);
    odom_time_ = stamp;
}

double SubControl::imu_heading(const rclcpp::Time& stamp) const {
    const double elapsed = imu_rate_time_ ? (stamp - *imu_rate_time_).seconds() : NAN;
    if (!(std::fabs(elapsed) <= IMU_FRESH)) {
        return NAN;
    }
    return imu_yaw_ + elapsed * (state_.orientation * state_.angular_velocity).z();
}

void SubControl::imu_callback(const sensor_msgs::msg::Imu::SharedPtr msg) {
    // The gyro is the freshest, least filtered rate, so rate feedback uses it rather than the EKF's copy.
    const auto& w = msg->angular_velocity;
    const auto& q = msg->orientation;
    if (!std::isfinite(w.x) || !std::isfinite(w.y) || !std::isfinite(w.z) || !std::isfinite(q.x) ||
        !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w) ||
        q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w < 1e-6) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                             "ignoring IMU data with NaN/inf or no orientation in it");
        return;
    }
    // Attitude is measured, whatever happens to the rates below.
    imu_time_ = stamp_of(msg->header);
    if (!imu_to_base_) {
        if (base_frame_.empty()) {
            return;  // odometry names base_link
        }
        try {
            const auto tf = tf_buffer_->lookupTransform(base_frame_, msg->header.frame_id, tf2::TimePointZero);
            const auto& r = tf.transform.rotation;
            imu_to_base_ = Eigen::Quaterniond(r.w, r.x, r.y, r.z).normalized();
        } catch (const tf2::TransformException& e) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                                 "no transform from %s to %s yet (%s); using the EKF's rates",
                                 msg->header.frame_id.c_str(), base_frame_.c_str(), e.what());
            return;
        }
    }
    state_.angular_velocity = *imu_to_base_ * Eigen::Vector3d(w.x, w.y, w.z);
    imu_yaw_ = rpy_from_quaternion(Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized() * imu_to_base_->conjugate()).z();
    imu_rate_time_ = imu_time_;
}

void SubControl::dvl_callback(const geometry_msgs::msg::TwistWithCovarianceStamped::SharedPtr msg) {
    dvl_time_ = stamp_of(msg->header);
    dvl_readings_.push_back(msg);
    if (dvl_readings_.size() > 3) {
        dvl_readings_.pop_front();
    }
    const auto& velocity = msg->twist.twist.linear;
    hindrance_.measured(dvl_time_->seconds(), {velocity.x, velocity.y}, state_.linear_velocity.head<2>().norm(),
                        pull());
    pass_on_stop(*dvl_time_);
}

void SubControl::pass_on_stop(const rclcpp::Time& now) {
    // They have the stamps they came with, so the EKF goes back to the moment of the collision and is right about the
    // way since, too.
    const auto readings = std::min(static_cast<std::size_t>(hindrance_.stopped(now.seconds())), dvl_readings_.size());
    for (std::size_t i = dvl_readings_.size() - readings; i < dvl_readings_.size(); ++i) {
        reckoned_velocity_pub_->publish(*dvl_readings_[i]);
    }
}

void SubControl::altitude_callback(const sensor_msgs::msg::Range::SharedPtr msg) {
    if (!std::isfinite(msg->range) || msg->range < msg->min_range || msg->range > msg->max_range) {
        return;
    }
    altitude_ = msg->range;
    altitude_time_ = stamp_of(msg->header);
}

void SubControl::kill_callback(const std_msgs::msg::Bool::SharedPtr msg) {
    if (msg->data) {
        kill_seen_ = true;
        if (!killed_ || recovering_) {
            marker_->clear();
        }
        recovering_ = false;
        set_armed(false);
        rebasing_ = false;
        publish_zero_thrusters(this->now());
    }
    killed_ = msg->data;
}

void SubControl::set_armed(bool armed) {
    if (armed == armed_) {
        return;
    }
    armed_ = armed;
    std_msgs::msg::Bool msg;
    msg.data = armed;
    armed_pub_->publish(msg);
}

ArmingInputs SubControl::arming_inputs(const rclcpp::Time& now) const {
    return {kill_seen_, age(odom_time_, now), age(imu_time_, now), z_variance_, age(depth_time_, now)};
}

ArmingLimits SubControl::arming_limits() const {
    const auto& safety = params_.safety;
    // A run that was going on without depth goes on without it.
    return {safety.require_kill_cycle, safety.odometry.thrusters_off_after, safety.imu.thrusters_off_after,
            safety.depth.z_feedback_off_above,
            recovering_ ? std::numeric_limits<double>::infinity() : safety.depth.missing_after};
}

bool SubControl::try_arm(const rclcpp::Time& now) {
    arming_blockers_ = arming_blockers(arming_inputs(now), arming_limits());
    if (arming_blockers_.empty()) {
        if (recovering_) {
            // The targets died with the old process, so hold until the next, and say so: a pose reset that moves
            // nothing, unless run() finds that the EKF is a new one too.
            generator_.reset(measured_pose());
            xy_measured_time_ = now;
            if (!frame_shift_) {
                reset_origin_ = Eigen::Isometry2d::Identity();
                reset_done_ = now;
                publish_pose_reset(false);
            }
        } else {
            // A new run: this pose becomes the odom origin once run() has had the EKF reset to it.
            seeded_ = false;
            commanded_ = !params_.safety.wait_for_command;
            reset_requested_.reset();
            reset_done_.reset();
        }
        recovering_ = false;
        last_command_.fill(0.0);
        RCLCPP_INFO(this->get_logger(), "armed");
        arming_logged_.reset();
        set_armed(true);
        return true;
    }
    // Not throttled by the clock: a sim clock that has not started yet stands still.
    if (!arming_logged_ || seconds_since(arming_logged_, now) >= 5.0) {
        RCLCPP_ERROR(this->get_logger(), "released, but not arming (the thrusters stay off) until:\n  %s",
                     join(arming_blockers_, "\n  ").c_str());
        arming_logged_ = now;
    }
    return false;
}

void SubControl::request_pose_reset(const rclcpp::Time& now) {
    reset_requested_ = now;
    reset_done_.reset();
    reset_origin_ = frame_shift_.value_or(Eigen::Isometry2d::Identity());
    if (!set_pose_client_->service_is_ready()) {
        RCLCPP_WARN(this->get_logger(), "EKF set_pose is not available; holding the pose the estimate has");
        reset_done_ = now;
        return;
    }
    // Not depth (pressure) or roll/pitch (gravity): the EKF would only jump back.
    const Eigen::Vector3d rpy = rpy_from_quaternion(state_.orientation);
    reset_origin_ = reset_origin_ * Eigen::Translation2d(state_.position.head<2>()) * Eigen::Rotation2Dd(rpy.z());
    const Eigen::Quaterniond level_heading = quaternion_from_rpy({rpy.x(), rpy.y(), 0.0});
    auto request = std::make_shared<robot_localization::srv::SetPose::Request>();
    request->pose.header.frame_id = odom_frame_;
    request->pose.header.stamp = now;
    request->pose.pose.pose.position.z = state_.position.z();
    // The EKF adopts the reset's covariance: keep z's, which says whether depth is measured (NaN: unknown). Less sure
    // of it at a release, where the board takes a new reference for its depth and the next one may differ.
    const double least = seeded_ ? 0.0 : 0.5 * params_.safety.depth.z_feedback_off_above;
    request->pose.pose.covariance[14] = std::isfinite(z_variance_) ? std::max(z_variance_, least) : 1e6;
    request->pose.pose.pose.orientation.w = level_heading.w();
    request->pose.pose.pose.orientation.x = level_heading.x();
    request->pose.pose.pose.orientation.y = level_heading.y();
    request->pose.pose.pose.orientation.z = level_heading.z();
    // A late reply to an earlier request (killed and released since) confirms nothing about this one.
    set_pose_client_->async_send_request(
        request, [this, requested = now](rclcpp::Client<robot_localization::srv::SetPose>::SharedFuture) {
            if (reset_requested_ == requested) {
                reset_done_ = this->now();
            }
        });
}

void SubControl::reset_pose_callback(const std::shared_ptr<std_srvs::srv::Trigger::Response>& response) {
    if (killed_ || !armed_) {
        response->message = "not armed: x, y and yaw are zeroed when it arms after a kill-switch release";
    } else if (!seeded_ || rebasing_) {
        response->message = "a pose reset is already under way";
    } else if (failsafe_) {
        response->message = "no state estimate";
    } else if (!set_pose_client_->service_is_ready()) {
        response->message = "EKF set_pose is not available";
    } else {
        start_rebase(this->now());
        response->success = true;
        response->message = commanded_ ? "zeroing x, y and yaw; holding here once the EKF confirms"
                                       : "zeroing x, y and yaw; let go, so the thrusters stay off";
        RCLCPP_INFO(this->get_logger(), "reset_pose: zeroing x, y and yaw");
    }
}

void SubControl::start_rebase(const rclcpp::Time& now) {
    rebasing_ = true;
    request_pose_reset(now);
}

void SubControl::rebase() {
    // x, y and yaw count from here, so hold here; depth, roll and pitch kept their frame and carry over.
    const Vector6d target = generator_.target();
    MotionCommand carry;
    carry.altitude = generator_.altitude();
    carry.surfacing = generator_.surfacing();
    for (const int axis : {Z, ROLL, PITCH}) {
        // reset() drops altitude and only a z POSITION restores it, so an altitude z without a target holds here.
        const bool position = generator_.mode(axis) == AxisMode::POSITION || (axis == Z && carry.altitude);
        carry.mode[axis] = position ? AxisMode::POSITION : AxisMode::HOLD;
        carry.position[axis] = target[axis];
    }
    generator_.reset(measured_pose());
    const std::string rejected = generator_.apply(carry, measured_pose(), fresh_altitude(this->now()));
    if (!rejected.empty()) {
        RCLCPP_WARN(this->get_logger(), "after the pose reset, holding depth and level: %s", rejected.c_str());
    }
    if (const double offset = wrap_angle(rpy_from_quaternion(state_.orientation).z() - imu_heading(*odom_time_));
        heading_offset_ && std::isfinite(offset)) {
        // Exact, however fast it was turning when the EKF reset or restarted.
        reset_origin_.linear() = Eigen::Rotation2Dd(*heading_offset_ - offset).toRotationMatrix();
        heading_offset_ = offset;
    } else {
        heading_offset_.reset();
    }
    hindrance_.reset();
    // Currents and buoyancy errors did not turn with the frame.
    controller_.rotate_world(-Eigen::Rotation2Dd(reset_origin_.rotation()).angle());
    // The command in force is not any more, and whoever gave it has to give it again in the new frame.
    acknowledge(0, "");
    rebasing_ = false;
    publish_pose_reset(false);
    RCLCPP_INFO(this->get_logger(), "pose re-zeroed: %s", commanded_ ? "holding here" : "still let go");
}

void SubControl::seed() {
    generator_.reset(measured_pose());
    controller_.reset();
    last_command_.fill(0.0);
    seeded_ = true;
    xy_measured_time_ = this->now();
    heading_offset_.reset();
    acknowledge(0, "");
    publish_pose_reset(true);
}

void SubControl::publish_pose_reset(bool new_run) {
    PoseReset msg;
    msg.header.stamp = reset_done_.value_or(this->now());
    msg.header.frame_id = odom_frame_;
    msg.count = ++pose_resets_;
    msg.new_run = new_run;
    msg.x = reset_origin_.translation().x();
    msg.y = reset_origin_.translation().y();
    msg.yaw = Eigen::Rotation2Dd(reset_origin_.rotation()).smallestAngle();
    pose_reset_pub_->publish(msg);
    frame_shift_.reset();
}

Vector6d SubControl::measured_pose() const {
    Vector6d pose;
    pose << state_.position, rpy_from_quaternion(state_.orientation);
    return pose;
}

Eigen::Vector2d SubControl::pull() const {
    constexpr double IN_A_SECOND = 1.0;  // [1/s]
    return (generator_.velocity() + IN_A_SECOND * (generator_.position() - measured_pose())).head<2>();
}

Vector6d SubControl::tracked_pose() const {
    Vector6d pose = measured_pose();
    if (generator_.altitude()) {
        pose[Z] = altitude_;
    }
    return pose;
}

double SubControl::seconds_since(const std::optional<rclcpp::Time>& stamp, const rclcpp::Time& now) const {
    // A future stamp means the clock jumped back (sim restart): stale, or no watchdog fires until it catches up.
    return stamp && *stamp <= now ? (now - *stamp).seconds() : std::numeric_limits<double>::infinity();
}

double SubControl::age(const std::optional<rclcpp::Time>& stamp, const rclcpp::Time& now) const {
    return message_age(stamp ? std::optional<double>(stamp->seconds()) : std::nullopt, now.seconds(),
                       params_.safety.max_stamp_lead);
}

rclcpp::Time SubControl::stamp_of(const std_msgs::msg::Header& header) const {
    const rclcpp::Time stamp(header.stamp, this->get_clock()->get_clock_type());
    return stamp.nanoseconds() == 0 ? this->now() : stamp;
}

double SubControl::fresh_altitude(const rclcpp::Time& now) const {
    return altitude_fresh(now) ? altitude_ : std::numeric_limits<double>::quiet_NaN();
}

bool SubControl::altitude_fresh(const rclcpp::Time& now) const {
    return age(altitude_time_, now) <= params_.safety.altitude.depth_hold_after;
}

bool SubControl::odometry_fresh(const rclcpp::Time& now) const {
    return age(odom_time_, now) <= params_.safety.odometry.thrusters_off_after;
}

bool SubControl::dvl_heard(const rclcpp::Time& now) const {
    return age(dvl_time_, now) <= params_.safety.dvl.xy_feedback_off_after;
}

bool SubControl::dvl_measured(const rclcpp::Time& now) const {
    return dvl_heard(now) && xy_velocity_variance_ <= params_.safety.dvl.xy_feedback_off_above;
}

bool SubControl::depth_heard(const rclcpp::Time& now) const {
    return age(depth_time_, now) <= params_.safety.depth.missing_after;
}

bool SubControl::depth_measured() const { return z_variance_ <= params_.safety.depth.z_feedback_off_above; }

bool SubControl::pose_reset_over(const rclcpp::Time& now) {
    if (reset_done_ && odom_time_ && *odom_time_ > *reset_done_) {
        return true;
    }
    if (seconds_since(reset_requested_, now) <= POSE_RESET_TIMEOUT) {
        return false;
    }
    RCLCPP_WARN(this->get_logger(), "EKF did not confirm the pose reset; holding the pose it has");
    reset_origin_ = frame_shift_.value_or(Eigen::Isometry2d::Identity());
    return true;
}

void SubControl::apply_command(const MotionCommand& command, const std::string& source, std::uint64_t id) {
    if (command.lets_go()) {
        // At any time: it is in no frame, and whoever sent it may not be there to send it again.
        let_go();
        acknowledge(id, "");
        return;
    }
    if (killed_ || !armed_) {
        RCLCPP_DEBUG(this->get_logger(), "ignoring %s while %s", source.c_str(), killed_ ? "killed" : "not armed");
        acknowledge(id, killed_ ? "killed" : "not armed");
        return;
    }
    if (!seeded_ || rebasing_) {
        RCLCPP_WARN(this->get_logger(), "ignoring %s while the pose is being re-zeroed", source.c_str());
        return;
    }
    const std::string rejected = generator_.apply(command, measured_pose(), fresh_altitude(this->now()));
    if (!rejected.empty()) {
        RCLCPP_WARN(this->get_logger(), "%s rejected: %s", source.c_str(), rejected.c_str());
    } else if (generator_.limp()) {
        let_go();
    } else {
        // The last run's mission may still send its stop.
        commanded_ = commanded_ || command.asks_for_motion();
        // Held, its reference has run on ahead, and would have to come all the way back first.
        let_go_ = let_go_ || (held_ && hindrance_.silent(this->now().seconds()));
    }
    acknowledge(id, rejected);
}

void SubControl::let_go() {
    if (commanded_) {
        RCLCPP_INFO(this->get_logger(), "let go: no thrust until a command asks for motion");
    }
    commanded_ = false;
    // What it has learnt of the water will be out of date by then.
    controller_.reset();
    publish_zero_thrusters(this->now());
    // At once: if this process dies now, the next one must not take hold of the vehicle.
    if (auto run = marker_->find(uptime(), params_.safety.resume_after_crash)) {
        run->commanded = false;
        marker_->refresh(uptime(), *run);
    }
}

void SubControl::acknowledge(std::uint64_t id, const std::string& rejected) {
    command_id_ = id;
    command_rejected_ = rejected;
    if (!rejected.empty()) {
        rejected_id_ = id;
    }
}

void SubControl::motion_setpoint_callback(const MotionSetpoint::SharedPtr msg) {
    const auto reject = [&](const std::string& reason) {
        RCLCPP_WARN(this->get_logger(), "motion_setpoint rejected: %s", reason.c_str());
        acknowledge(msg->id, reason);
    };
    MotionCommand command;
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (msg->mode[axis] > MotionSetpoint::EFFORT) {
            reject(std::format("unknown mode {} on {}", msg->mode[axis], AXIS_NAMES[axis]));
            return;
        }
        command.mode[axis] = static_cast<AxisMode>(msg->mode[axis]);
        command.position[axis] = msg->position[axis];
        command.velocity[axis] = msg->velocity[axis];
        command.effort[axis] = msg->effort[axis];
    }
    if (msg->velocity_frame > MotionSetpoint::WORLD) {
        reject(std::format("unknown velocity_frame {}", msg->velocity_frame));
        return;
    }
    // NaN or inf would latch a stream that was meant to stop.
    if (!std::isfinite(msg->timeout) || msg->timeout < 0.0) {
        reject(std::format("timeout must be finite and non-negative, not {}", msg->timeout));
        return;
    }
    if (!(msg->speed >= 0.0 && msg->speed <= 1.0)) {
        reject(std::format("speed must be a fraction from 0 to 1, not {}", msg->speed));
        return;
    }
    command.speed = msg->speed > 0.0 ? msg->speed : 1.0;
    command.velocity_frame =
        msg->velocity_frame == MotionSetpoint::WORLD ? VelocityFrame::WORLD : VelocityFrame::HEADING;
    command.altitude = msg->altitude;
    command.surfacing = msg->surfacing;
    const double min_depth = params_.safety.min_depth;
    if (command.mode[Z] == AxisMode::POSITION && !command.altitude && !command.surfacing && min_depth > 0.0 &&
        command.position[Z] > -min_depth) {
        RCLCPP_WARN(this->get_logger(), "z = %.2f m is above safety.min_depth: stopping at %.2f m", command.position[Z],
                    -min_depth);
    }
    if (msg->timeout > 0.0) {
        // From when it was sent, if known and earlier: a queued command has less time left, not more.
        const rclcpp::Time now = this->now();
        const rclcpp::Time sent = stamp_of(msg->header);
        const double start = std::min(now.seconds(), sent.seconds());
        // Positive: 0 means latched.
        command.expires = std::max(start + msg->timeout, std::numeric_limits<double>::min());
    }
    apply_command(command, "motion_setpoint", msg->id);
}

void SubControl::publish_thrusters(const rclcpp::Time& now, const ThrusterArray& command) {
    sub_control_interfaces::msg::ThrusterCommand msg;
    msg.header.stamp = now;
    std::ranges::copy(command, msg.command.begin());
    thruster_pub_->publish(msg);
}

void SubControl::publish_zero_thrusters(const rclcpp::Time& now) {
    publish_thrusters(now, ThrusterArray{});
    last_command_.fill(0.0);
    last_output_ = ThrusterOutput{};
    last_wrench_.setZero();
    // Without thrust it goes nowhere, and nothing need hold it.
    hindrance_.reset();
    held_ = let_go_ = false;
}

void SubControl::update_measured(const rclcpp::Time& now) {
    const bool dvl_ok = dvl_measured(now);
    const bool depth_ok = depth_measured();
    const bool hears_depth = depth_heard(now);
    if (dvl_ok) {
        xy_measured_time_ = now;
    }
    const bool reckoning = !dvl_ok && seconds_since(xy_measured_time_, now) <= params_.safety.dvl.dead_reckon_for;
    if (dvl_ok && !dvl_ok_) {
        RCLCPP_INFO(this->get_logger(), "x/y velocity measured: x/y feedback on");
    } else if (!dvl_ok && dvl_ok_) {
        const std::string why =
            dvl_heard(now)
                ? std::format("the EKF rejects the DVL (x/y velocity variance {:.3g} m^2/s^2)", xy_velocity_variance_)
                : std::format("no DVL velocity for {:g} s", params_.safety.dvl.xy_feedback_off_after);
        RCLCPP_WARN(this->get_logger(), "%s: x/y feedback off, %s", why.c_str(),
                    reckoning ? "going on by dead reckoning" : "and no thrust, until it returns");
    } else if (!reckoning && reckoning_ && !dvl_ok) {
        RCLCPP_WARN(this->get_logger(), "still no DVL after %g s: no x/y thrust until it returns",
                    params_.safety.dvl.dead_reckon_for);
    }
    if (depth_ok && !depth_ok_) {
        RCLCPP_INFO(this->get_logger(), "z measured: z feedback on");
    } else if (!depth_ok && depth_ok_) {
        RCLCPP_ERROR(this->get_logger(), "z variance %.3g m^2 above %.3g (no depth?): z feedback off, floating up",
                     z_variance_, params_.safety.depth.z_feedback_off_above);
    }
    if (!hears_depth && depth_heard_) {
        RCLCPP_ERROR(this->get_logger(), "no depth for %g s: z goes on by the DVL alone, while that lasts",
                     params_.safety.depth.missing_after);
    } else if (hears_depth && !depth_heard_ && depth_ok_) {
        RCLCPP_INFO(this->get_logger(), "depth is back");
    }
    dvl_ok_ = dvl_ok;
    depth_ok_ = depth_ok;
    depth_heard_ = hears_depth;
    reckoning_ = reckoning;
}

void SubControl::run() {
    const rclcpp::Time now = this->now();
    const double dt =
        last_update_time_ ? std::clamp((now - *last_update_time_).seconds(), 1e-4, 0.1) : 1.0 / params_.control_rate_hz;
    last_update_time_ = now;

    imu_ok_ = age(imu_time_, now) <= params_.safety.imu.thrusters_off_after;
    update_measured(now);

    if (killed_ || (!armed_ && !try_arm(now))) {
        publish_zero_thrusters(now);
        publish_diagnostics(now, last_output_, Vector6d::Zero());
        return;
    }
    if (const double up = uptime(); up - marked_ >= MARK_EVERY && seeded_ && !rebasing_ && !frame_shift_ &&
                                    params_.safety.resume_after_crash > 0.0) {
        marked_ = up;
        const RunState run{.pose_resets = pose_resets_,
                           .commanded = commanded_ && !generator_.surfacing(),
                           .ekf = ekf_,
                           .position = state_.position,
                           .yaw = rpy_from_quaternion(state_.orientation).z(),
                           .heading_offset = heading_offset_.value_or(NAN)};
        if (!marker_->refresh(up, run)) {
            RCLCPP_WARN_ONCE(this->get_logger(), "cannot write the run marker: a crash of this node will end the run");
        }
    }

    // No estimate, or no measured attitude (acting on a drifting one can roll the vehicle): let the hull float up.
    std::string failsafe;
    if (!odometry_fresh(now)) {
        failsafe = std::format("no odometry for {:.2f} s", params_.safety.odometry.thrusters_off_after);
    } else if (!imu_ok_) {
        failsafe = std::format("no IMU for {:.2f} s", params_.safety.imu.thrusters_off_after);
    }
    if (!failsafe.empty()) {
        if (!failsafe_ || failsafe != failsafe_reason_) {
            RCLCPP_ERROR(this->get_logger(), "%s: thrusters off", failsafe.c_str());
        }
        failsafe_ = true;
        failsafe_reason_ = failsafe;
        publish_zero_thrusters(now);
        publish_diagnostics(now, last_output_, Vector6d::Zero());
        return;
    }
    if (failsafe_) {
        RCLCPP_WARN(this->get_logger(), "state estimate and IMU are back; resuming");
        failsafe_ = false;
        failsafe_reason_.clear();
        // From rest where it has drifted to, not at the speed it had.
        generator_.restart(tracked_pose());
    }

    if (frame_shift_ && seeded_ && !rebasing_) {
        const Eigen::Vector2d origin = frame_shift_->translation();
        RCLCPP_ERROR(this->get_logger(), "the state estimate jumped: its origin is now where %.2f, %.2f (%.0f deg) was",
                     origin.x(), origin.y(),
                     Eigen::Rotation2Dd(frame_shift_->rotation()).smallestAngle() * 180.0 / std::numbers::pi);
        start_rebase(now);
    }
    if (rebasing_) {
        if (!pose_reset_over(now)) {
            // References are in the old frame until the EKF re-zeros: keep the thrust, don't chase or drop the hold.
            publish_thrusters(now, last_command_);
            publish_diagnostics(now, last_output_, last_wrench_);
            return;
        }
        rebase();
    }

    if (!seeded_) {
        if (!reset_requested_) {
            request_pose_reset(now);
        }
        if (!pose_reset_over(now)) {
            publish_zero_thrusters(now);
            return;
        }
        seed();
    }

    if (!commanded_) {
        // Nothing has been asked of it since the release, or since it was let go, and the propellers must not start by
        // themselves.
        generator_.reset(measured_pose());
        publish_zero_thrusters(now);
        publish_diagnostics(now, last_output_, Vector6d::Zero());
        return;
    }

    if (generator_.altitude() && !altitude_fresh(now)) {
        RCLCPP_WARN(this->get_logger(), "lost DVL altitude: holding depth instead");
        generator_.drop_altitude(state_.position.z());
    }

    const AxisRoles roles = axis_roles(dvl_ok_, reckoning_, depth_ok_, controllable_, straight_);
    std::array<bool, NUM_DOF> active{};
    std::array<bool, NUM_DOF> held{};
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        generator_.set_passive(axis, roles.follows[axis] || (axis <= Y && let_go_));
        const bool pushed = generator_.mode(axis) == AxisMode::EFFORT;
        active[axis] = roles.feedback[axis] && !pushed;
        held[axis] = roles.holds[axis] && !pushed;
    }

    const Vector6d pose = tracked_pose();
    ReferenceLimits limits = limits_;
    if (params_.safety.min_depth > 0.0) {
        // In altitude while z tracks that: a prop under the DVL must not lift the vehicle out of the water.
        limits.z_max = pose[Z] - state_.position.z() - params_.safety.min_depth;
    }
    generator_.update(now.seconds(), dt, pose, limits);
    hindrance_.turned(now.seconds(), wrap_angle(pose[YAW] - generator_.position()[YAW]), generator_.velocity()[YAW],
                      pull());
    pass_on_stop(now);
    publish_expected_velocity(now);
    ControlReference reference{generator_.position(), generator_.velocity(), generator_.acceleration()};
    if (held_ && hindrance_.silent(now.seconds())) {
        // Then the estimate stands still, and so must the vehicle, whether or not it has got free since: pushed on, by
        // the reference or by all that has built up while it was held, it swam away from it.
        reference.velocity.head<2>().setZero();
        reference.acceleration.head<2>().setZero();
        active[X] = active[Y] = held[X] = held[Y] = false;
    }

    VehicleState tracked = state_;
    tracked.position.z() = pose[Z];
    Vector6d wrench = controller_.update(tracked, reference, active, dt, held);
    if (!depth_ok_) {
        // Stop holding against buoyancy so the vehicle rises.
        wrench.head<3>() -=
            gains_.restoring_feedforward * model_.restoring_hold(state_.orientation, state_.orientation).head<3>();
    }
    // After the buoyancy hold comes off, so an EFFORT axis gets exactly its effort.
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (generator_.mode(axis) == AxisMode::EFFORT) {
            wrench[axis] = generator_.effort(axis);
        }
    }
    // Nothing non-finite may reach the thrusters or, via achieved(), the integrators. Inputs are checked: a bug.
    if (!wrench.allFinite()) {
        RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                              "non-finite wrench: thrusters off, integrators reset");
        controller_.reset();
        publish_zero_thrusters(now);
        publish_diagnostics(now, last_output_, Vector6d::Zero());
        return;
    }

    const ThrusterOutput output = drive_thrusters(allocator_, wrench, thruster_settings_, last_command_, dt);
    controller_.achieved(output.achieved, dt);
    publish_thrusters(now, output.command);
    last_command_ = output.command;
    last_output_ = output;
    last_wrench_ = wrench;
    publish_diagnostics(now, output, wrench);
}

void SubControl::publish_expected_velocity(const rclcpp::Time& now) {
    // The reference's motion, as the control that makes the EKF's model follow it. An EFFORT says nothing about where
    // the vehicle goes, so there it stays at the speed it has.
    Eigen::Vector3d velocity = state_.orientation * state_.linear_velocity;
    const Eigen::Vector3d asked = (generator_.velocity() + generator_.acceleration() / EKF_ACCELERATION_GAIN).head<3>();
    const bool held = hindrance_.holds(now.seconds(), state_.position.head<2>(), pull());
    if (held && !held_) {
        RCLCPP_WARN(this->get_logger(), "something holds the vehicle: it does not go where it is sent");
    }
    // Its reference has got ahead of the estimate meanwhile. The DVL would make up for that, but without it every later
    // move would end that much short.
    let_go_ = held_ && !held && hindrance_.silent(now.seconds());
    held_ = held;
    if (hindrance_.left(velocity.head<2>(), pull())) {
        // What the integrators gathered while it was held would go on pressing it there.
        controller_.restore_level_forces();
    }
    if (held_) {
        velocity.head<2>().setZero();
    } else if (generator_.mode(X) != AxisMode::EFFORT) {
        velocity.head<2>() = asked.head<2>();
    }
    if (generator_.mode(Z) != AxisMode::EFFORT) {
        velocity.z() = asked.z();
    }
    velocity = state_.orientation.conjugate() * velocity;
    // The EKF keeps velocity in body axes and does not know that a turn moves them: 0.2 s, the DVL's delay, of a spin
    // at 1.5 rad/s are 17 degrees.
    velocity -= state_.angular_velocity.cross(state_.linear_velocity) / EKF_ACCELERATION_GAIN;
    geometry_msgs::msg::TwistStamped msg;
    msg.header.stamp = now;
    msg.header.frame_id = base_frame_;
    msg.twist.linear.x = velocity.x();
    msg.twist.linear.y = velocity.y();
    msg.twist.linear.z = velocity.z();
    expected_velocity_pub_->publish(msg);

    // Not while the DVL can be heard, even if the EKF rejects it: it accepts it again only once it is unsure enough.
    if (!dvl_heard(now) && generator_.mode(X) != AxisMode::EFFORT) {
        velocity.setZero();
        if (!held_) {
            velocity = state_.orientation.conjugate() * generator_.velocity().head<3>();
        }
        geometry_msgs::msg::TwistWithCovarianceStamped reckoned;
        reckoned.header = msg.header;
        reckoned.twist.twist.linear.x = velocity.x();
        reckoned.twist.twist.linear.y = velocity.y();
        reckoned.twist.covariance[0] = RECKONED_VARIANCE;
        reckoned.twist.covariance[7] = RECKONED_VARIANCE;
        reckoned_velocity_pub_->publish(reckoned);
    }
}

void SubControl::publish_diagnostics(const rclcpp::Time& now, const ThrusterOutput& output, const Vector6d& wrench) {
    const Vector6d pose = tracked_pose();
    const Vector6d target = generator_.target();
    const Eigen::Matrix3d R = state_.orientation.toRotationMatrix();

    // The mission's view: distance to the commanded target.
    sub_control_interfaces::msg::Error error;
    error.header.stamp = now;
    error.command_id = command_id_;
    error.command_rejected = !command_rejected_.empty();
    error.rejected_id = rejected_id_;
    error.altitude = generator_.altitude();
    const bool fresh = odometry_fresh(now);
    error.xy_measured = fresh && dvl_ok_;
    error.z_measured = fresh && depth_ok_;
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        error.mode[axis] = static_cast<uint8_t>(generator_.mode(axis));
    }
    Eigen::Vector3d velocity_world = generator_.velocity().head<3>();
    Eigen::Vector3d rpy_target = pose.tail<3>();
    Eigen::Vector3d rpy_rates = generator_.velocity().tail<3>();
    if (generator_.mode(X) == AxisMode::VELOCITY) {
        const Eigen::Vector2d v{generator_.velocity_target(X), generator_.velocity_target(Y)};
        velocity_world.head<2>() = generator_.velocity_frame() == VelocityFrame::HEADING
                                       ? Eigen::Rotation2Dd(generator_.position()[YAW]) * v
                                       : v;
    }
    if (generator_.mode(Z) == AxisMode::VELOCITY) {
        velocity_world.z() = generator_.velocity_target(Z);
    }
    for (int i = 0; i < 3; ++i) {
        if (seeded_ && generator_.mode(i) == AxisMode::POSITION) {
            error.pos_error[i] = target[i] - pose[i];
        }
        if (generator_.mode(ROLL + i) == AxisMode::POSITION) {
            rpy_target[i] = target[ROLL + i];
        } else if (generator_.mode(ROLL + i) == AxisMode::VELOCITY) {
            rpy_rates[i] = generator_.velocity_target(ROLL + i);
        }
    }
    const Eigen::Vector3d att_error =
        seeded_ ? attitude_error(quaternion_from_rpy(rpy_target), state_.orientation) : Eigen::Vector3d::Zero();
    const Eigen::Vector3d vel_error = R.transpose() * velocity_world - state_.linear_velocity;
    const Eigen::Vector3d angvel_error = euler_rates_to_body(pose.tail<3>(), rpy_rates) - state_.angular_velocity;
    for (int i = 0; i < 3; ++i) {
        error.vel_error[i] = vel_error[i];
        error.att_error[i] = att_error[i];
        error.angvel_error[i] = angvel_error[i];
    }
    error_pub_->publish(error);

    sub_control_interfaces::msg::ControllerStatus status;
    status.header.stamp = now;
    const Vector6d reference_position = generator_.position();
    const Vector6d reference_velocity = generator_.velocity();
    const Vector6d reference_acceleration = generator_.acceleration();
    const Vector6d integral = controller_.integral();
    const Vector6d disturbance = controller_.disturbance();
    status.let_go = armed_ && !commanded_;
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        // Whoever watches must not take it for held.
        status.mode[axis] = static_cast<uint8_t>(status.let_go ? AxisMode::EFFORT : generator_.mode(axis));
        const bool angle = axis >= ROLL;
        status.target[axis] = angle ? wrap_angle(target[axis]) : target[axis];
        status.reference_position[axis] = angle ? wrap_angle(reference_position[axis]) : reference_position[axis];
        status.reference_velocity[axis] = reference_velocity[axis];
        status.reference_acceleration[axis] = reference_acceleration[axis];
        status.wrench_command[axis] = wrench[axis];
        status.wrench_achieved[axis] = output.achieved[axis];
        status.integral[axis] = integral[axis];
        status.disturbance[axis] = disturbance[axis];
        status.axis_controllable[axis] = controllable_[axis];
    }
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        status.thruster_force[t] = output.force[t];
        status.thruster_command[t] = output.command[t];
        status.thruster_saturated[t] = output.saturated[t];
        status.thruster_health[t] = thruster_settings_.health[t];
    }
    status.thruster_current = output.current;
    status.current_limited = output.current_limited;
    status.altitude = generator_.altitude();
    status.pose_resets = pose_resets_;
    status.killed = killed_;
    status.armed = armed_;
    status.failsafe = failsafe_;
    status.imu_ok = imu_ok_;
    status.dvl_ok = dvl_ok_;
    status.depth_ok = depth_ok_;
    status.altitude_ok = altitude_fresh(now);
    status.state_age = std::min(age(odom_time_, now), 1e9);
    status.command_id = command_id_;
    status.command_rejected = !command_rejected_.empty();
    status_pub_->publish(status);
}

void SubControl::diagnose_arming(diagnostic_updater::DiagnosticStatusWrapper& status) {
    using diagnostic_msgs::msg::DiagnosticStatus;
    if (killed_) {
        status.summary(DiagnosticStatus::OK, "killed");
    } else if (!armed_) {
        status.summary(DiagnosticStatus::ERROR, "released but not armed: " + join(arming_blockers_, "; "));
    } else if (failsafe_) {
        status.summary(DiagnosticStatus::ERROR, "failsafe, thrusters off: " + failsafe_reason_);
    } else if (!seeded_ || rebasing_) {
        status.summary(DiagnosticStatus::OK, "armed, waiting for the EKF's pose reset");
    } else if (!commanded_) {
        status.summary(DiagnosticStatus::OK, "armed, but let go: no thrust until a command asks for motion");
    } else {
        status.summary(DiagnosticStatus::OK, "armed");
    }
    status.add("killed", killed_);
    status.add("kill switch engaged since startup", kill_seen_);
    status.add("armed", armed_);
    status.add("let go", armed_ && !commanded_);
    status.add("last command id", command_id_);
    status.add("last command rejected", command_rejected_.empty() ? "no" : command_rejected_);
}

void SubControl::diagnose_sensors(diagnostic_updater::DiagnosticStatusWrapper& status) {
    using diagnostic_msgs::msg::DiagnosticStatus;
    const rclcpp::Time now = this->now();
    const auto add_age = [&](const char* name, const std::optional<rclcpp::Time>& stamp) {
        const double a = age(stamp, now);
        status.add(std::string(name) + " age [s]", std::isfinite(a) ? std::format("{:.2f}", a) : "none");
    };
    add_age("odometry/filtered", odom_time_);
    add_age("imu/data", imu_time_);
    add_age("dvl/velocity", dvl_time_);
    add_age("odometry/depth", depth_time_);
    add_age("altitude", altitude_time_);
    status.add("x/y velocity variance [m^2/s^2]", std::format("{:.3g}", xy_velocity_variance_));
    status.add("z variance [m^2]", std::format("{:.3g}", z_variance_));
    std::vector<std::string> missing;
    for (const auto& [ok, name] :
         {std::pair{odometry_fresh(now), "state estimate"}, {imu_ok_, "IMU"}, {depth_measured(), "depth"}}) {
        if (!ok) {
            missing.emplace_back(name);
        }
    }
    if (!missing.empty()) {
        status.summary(DiagnosticStatus::ERROR, "stale or missing: " + join(missing, ", "));
    } else if (!depth_heard(now)) {
        status.summary(DiagnosticStatus::ERROR, "no depth (odometry/depth): z goes on by the DVL alone");
    } else if (!dvl_measured(now)) {
        status.summary(DiagnosticStatus::WARN, "x/y velocity not measured (DVL bottom lock?): dead reckoning");
    } else if (held_) {
        status.summary(DiagnosticStatus::WARN,
                       "all fresh, but something holds the vehicle: it does not go where it is sent");
    } else {
        status.summary(DiagnosticStatus::OK, "all fresh");
    }
}

void SubControl::diagnose_thrusters(diagnostic_updater::DiagnosticStatusWrapper& status) {
    using diagnostic_msgs::msg::DiagnosticStatus;
    std::vector<std::string> failed;
    std::vector<std::string> saturated;
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        const std::string& name = params_.thruster_names[t];
        status.add(std::format("thruster {} command", name), std::format("{:.3f}", last_output_.command[t]));
        status.add(std::format("thruster {} health", name), std::format("{:.2f}", thruster_settings_.health[t]));
        if (thruster_settings_.health[t] <= 0.0) {
            failed.push_back(name);
        }
        if (last_output_.saturated[t]) {
            saturated.push_back(name);
        }
    }
    status.add("current [A]", std::format("{:.1f}", last_output_.current));
    std::vector<std::string> lost;
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (!controllable_[axis]) {
            lost.emplace_back(AXIS_NAMES[axis]);
        }
    }
    if (!lost.empty()) {
        status.summary(DiagnosticStatus::ERROR,
                       "cannot control " + join(lost, ", ") + " (failed: " + join(failed, ", ") + ")");
    } else if (!failed.empty()) {
        status.summary(DiagnosticStatus::WARN, "failed: " + join(failed, ", ") + "; allocating around them");
    } else if (last_output_.current_limited) {
        status.summary(DiagnosticStatus::WARN, std::format("held to {:g} A", thruster_settings_.current_limit));
    } else if (!saturated.empty()) {
        status.summary(DiagnosticStatus::WARN, "saturated: " + join(saturated, ", "));
    } else {
        status.summary(DiagnosticStatus::OK, "ok");
    }
}
