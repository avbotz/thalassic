#include "sub_control/sub_control.hpp"

#include "sub_control/arming.hpp"
#include "sub_control/parameters.hpp"
#include "sub_control/rotations.hpp"

#include <rmw/types.h>
#include <rclcpp_components/register_node_macro.hpp>
#include <tf2/exceptions.hpp>
#include <tf2/time.hpp>
#include <tf2_eigen/tf2_eigen.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

using sub_control_interfaces::msg::MotionSetpoint;
using sub_control_interfaces::msg::PoseReset;

namespace sub_control {

namespace {

constexpr double UNKNOWN = std::numeric_limits<double>::infinity();
constexpr double DEPTH_TIMEOUT = 2.0;       // [s]
constexpr double POSE_RESET_TIMEOUT = 1.0;  // [s]
constexpr double MARK_PERIOD = 0.1;         // [s]
constexpr double MIN_DT = 1e-4;             // [s]
constexpr double MAX_DT = 0.1;              // [s]
static_assert(sizeof(PublisherId) == RMW_GID_STORAGE_SIZE);

PublisherId publisher_of(const rclcpp::MessageInfo& info) {
    PublisherId id{};
    std::ranges::copy(info.get_rmw_message_info().publisher_gid.data, id.begin());
    return id;
}

EstimateStep step_between(const EkfOdometry& last, const EkfOdometry& next) {
    // The first DVL velocity after a gap rightly moves the estimate by as much as it was unsure of.
    return {.last = last.state,
            .next = next.state,
            .elapsed = last.stamp ? (*next.stamp - *last.stamp).seconds() : UNKNOWN,
            .distance = last.stamp ? 0.5 + 3.0 * std::sqrt(last.x_variance) : UNKNOWN,
            .restarted = next.ekf != last.ekf};
}

}

SubControl::SubControl(const rclcpp::NodeOptions& options)
    : Node("sub_control", options),
      param_listener_(std::make_unique<ParamListener>(get_node_parameters_interface(), get_logger())),
      estimate_(get_clock()),
      tf_buffer_(get_clock()) {
    apply_parameters(param_listener_->get_params());
    param_listener_->setUserCallback([this](const Params& params) { apply_parameters(params); });

    marker_ = std::make_unique<RunMarker>(get_effective_namespace(),
                                          get_node_base_interface()->get_context()->get_domain_id());
    if (const auto run = marker_->find(params_.safety.resume_after_crash)) {
        take_over(*run);
    }
    tf_listener_ = std::make_unique<tf2_ros::StaticTransformListener>(tf_buffer_, this, false);
    advertise();
    subscribe();
    control_timer_ = create_timer(std::chrono::duration<double>(1.0 / params_.control_rate_hz), [this] { run(); });

    diagnostics_ = std::make_unique<diagnostic_updater::Updater>(this);
    diagnostics_->setHardwareID(get_namespace());
    diagnostics_->add("arming", this, &SubControl::diagnose_arming);
    diagnostics_->add("sensors", this, &SubControl::diagnose_sensors);
    diagnostics_->add("thrusters", this, &SubControl::diagnose_thrusters);
}

SubControl::~SubControl() { marker_->clear(); }

void SubControl::take_over(const RunState& run) {
    RCLCPP_ERROR(get_logger(), "the last sub_control died while armed: carrying on with its run");
    phase_ = Phase::TAKING_OVER;
    kill_seen_ = true;
    commanded_ = run.commanded;
    pose_resets_ = run.pose_resets;
    estimate_.start_from(run);
    frame_ = OdomFrame(run.heading_offset);
}

void SubControl::advertise() {
    const auto latched = rclcpp::QoS(1).transient_local();
    thruster_pub_ = create_publisher<sub_control_interfaces::msg::ThrusterCommand>("control/thrusters", 10);
    error_pub_ = create_publisher<sub_control_interfaces::msg::Error>("control/error", 10);
    status_pub_ = create_publisher<sub_control_interfaces::msg::ControllerStatus>("control/status", 10);
    armed_pub_ = create_publisher<std_msgs::msg::Bool>("control/armed", latched);
    armed_pub_->publish(std_msgs::msg::Bool().set__data(false));
    pose_reset_pub_ = create_publisher<PoseReset>("control/pose_reset", latched);
    expected_velocity_pub_ =
        create_publisher<geometry_msgs::msg::TwistStamped>("control/expected_velocity", rclcpp::QoS(1));
    reckoned_velocity_pub_ = create_publisher<geometry_msgs::msg::TwistWithCovarianceStamped>(
        "control/reckoned_velocity", rclcpp::SensorDataQoS());
    set_pose_client_ = create_client<robot_localization::srv::SetPose>("set_pose");
    reset_pose_srv_ = create_service<std_srvs::srv::Trigger>(
        "~/reset_pose",
        [this](const std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response) {
            reset_pose_callback(*response);
        });
}

void SubControl::subscribe() {
    const rclcpp::SensorDataQoS sensor;
    subscriptions_ = {
        create_subscription<nav_msgs::msg::Odometry>(
            "odometry/filtered", 10,
            [this](const nav_msgs::msg::Odometry& msg, const rclcpp::MessageInfo& info) { odom_callback(msg, info); }),
        create_subscription<sensor_msgs::msg::Imu>("imu/data", sensor,
                                                   [this](const sensor_msgs::msg::Imu& msg) { imu_callback(msg); }),
        create_subscription<geometry_msgs::msg::TwistWithCovarianceStamped>(
            "dvl/velocity", sensor,
            [this](const geometry_msgs::msg::TwistWithCovarianceStamped& msg) { dvl_callback(msg); }),
        create_subscription<nav_msgs::msg::Odometry>(
            "odometry/depth", sensor, [this](const nav_msgs::msg::Odometry& msg) { estimate_.update_depth(msg); }),
        create_subscription<sensor_msgs::msg::Range>(
            "altitude", sensor, [this](const sensor_msgs::msg::Range& msg) { estimate_.update_altitude(msg); }),
        create_subscription<std_msgs::msg::Bool>("kill_switch", rclcpp::QoS(1).transient_local(),
                                                 [this](const std_msgs::msg::Bool& msg) { kill_callback(msg); }),
        create_subscription<MotionSetpoint>("motion_setpoint", 10,
                                            [this](const MotionSetpoint& msg) { motion_setpoint_callback(msg); }),
    };
}

void SubControl::apply_parameters(const Params& params) {
    params_ = params;
    limits_ = sub_control::reference_limits(params);
    estimate_.set_limits(params.safety);
    controller_.set_model(vehicle_model(params));
    controller_.set_gains(control_gains(params));
    const Thrusters before = thrusters_;
    thrusters_.set_layout(thruster_geometries(params), controller_.model().center_of_gravity);
    thrusters_.set_settings(thruster_settings(params));
    log_thruster_changes(before);
}

bool SubControl::armed() const {
    return phase_ == Phase::ZEROING || phase_ == Phase::RUNNING || phase_ == Phase::REZEROING;
}

bool SubControl::in_run_frame() const { return phase_ != Phase::NO_RUN && phase_ != Phase::ZEROING; }

void SubControl::enter(Phase phase) {
    const bool was_armed = armed();
    phase_ = phase;
    if (armed() != was_armed) {
        armed_pub_->publish(std_msgs::msg::Bool().set__data(armed()));
    }
}

void SubControl::odom_callback(const nav_msgs::msg::Odometry& msg, const rclcpp::MessageInfo& info) {
    const std::optional<EkfOdometry> next = estimate_.read(msg, publisher_of(info));
    if (!next) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                             "ignoring odometry with NaN/inf or no orientation in it");
        return;
    }
    if (phase_ != Phase::REZEROING) {
        const double imu_heading = estimate_.imu_heading(*next->stamp);
        if (in_run_frame()) {
            frame_.follow(step_between(estimate_.odometry(), *next), imu_heading);
        }
        frame_.learn_heading(yaw_of(next->state.orientation), imu_heading);
    }
    estimate_.update(*next);
}

void SubControl::imu_callback(const sensor_msgs::msg::Imu& msg) {
    const std::string& base_frame = estimate_.odometry().base_frame;
    if (!imu_to_base_ && !base_frame.empty()) {
        try {
            const auto mount = tf_buffer_.lookupTransform(base_frame, msg.header.frame_id, tf2::TimePointZero);
            tf2::fromMsg(mount.transform.rotation, imu_to_base_.emplace());
        } catch (const tf2::TransformException& e) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                                 "no transform from %s to %s yet (%s); using the EKF's rates",
                                 msg.header.frame_id.c_str(), base_frame.c_str(), e.what());
        }
    }
    if (!estimate_.update(msg, imu_to_base_)) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                             "ignoring IMU data with NaN/inf or no orientation in it");
    }
}

void SubControl::dvl_callback(const geometry_msgs::msg::TwistWithCovarianceStamped& msg) {
    estimate_.update_dvl(msg);
    const auto& velocity = msg.twist.twist.linear;
    hindrance_.measured(estimate_.stamp_of(msg.header).seconds(), std::hypot(velocity.x, velocity.y), pull());
}

void SubControl::kill_callback(const std_msgs::msg::Bool& msg) {
    if (msg.data) {
        kill_seen_ = true;
        if (!killed_ || phase_ == Phase::TAKING_OVER) {
            marker_->clear();
        }
        enter(in_run_frame() ? Phase::ENDED : Phase::NO_RUN);
        stop_thrusters(now());
    }
    killed_ = msg.data;
}

void SubControl::run() {
    const rclcpp::Time now = this->now();
    const double dt =
        last_cycle_ ? std::clamp((now - *last_cycle_).seconds(), MIN_DT, MAX_DT) : 1.0 / params_.control_rate_hz;
    last_cycle_ = now;
    const Measured before = std::exchange(measured_, estimate_.measured());
    log_changes(before, measured_);

    if (killed_ || (!armed() && !try_arm())) {
        stop_thrusters(now);
        publish_status(now);
        return;
    }
    mark_run();
    if (const std::string lost = lost_estimate(); !lost.empty()) {
        if (std::exchange(failsafe_reason_, lost) != lost) {
            RCLCPP_ERROR(get_logger(), "%s: thrusters off", lost.c_str());
        }
        stop_thrusters(now);
        publish_status(now);
        return;
    }
    if (!std::exchange(failsafe_reason_, "").empty()) {
        RCLCPP_WARN(get_logger(), "state estimate and IMU are back; resuming");
        generator_.restart(tracked_pose());
    }
    if (!frame_is_settled(now)) {
        return;
    }
    if (commanded_) {
        fly(now, dt);
    } else {
        generator_.reset(estimate_.state().pose());
        stop_thrusters(now);
    }
    publish_status(now);
}

bool SubControl::try_arm() {
    const double depth_timeout = phase_ == Phase::TAKING_OVER ? UNKNOWN : DEPTH_TIMEOUT;
    const auto& safety = params_.safety;
    arming_blockers_ = arming_blockers({.kill_cycle_seen = kill_seen_,
                                        .state_age = estimate_.odometry_age(),
                                        .imu_age = estimate_.imu_age(),
                                        .z_variance = estimate_.odometry().z_variance,
                                        .depth_age = estimate_.depth_age()},
                                       {.require_kill_cycle = safety.require_kill_cycle,
                                        .state_timeout = safety.odometry.thrusters_off_after,
                                        .imu_timeout = safety.imu.thrusters_off_after,
                                        .z_variance_max = safety.depth.z_feedback_off_above,
                                        .depth_timeout = depth_timeout});
    if (!arming_blockers_.empty()) {
        log_arming_blockers();
        return false;
    }
    RCLCPP_INFO(get_logger(), "armed");
    if (phase_ == Phase::TAKING_OVER) {
        generator_.reset(estimate_.state().pose());
        if (!frame_.jump()) {
            frame_.keep_origin();
            reset_done_ = now();
            publish_pose_reset(false);
        }
        enter(Phase::RUNNING);
    } else {
        commanded_ = false;
        reset_requested_.reset();
        reset_done_.reset();
        enter(Phase::ZEROING);
    }
    return true;
}

void SubControl::mark_run() {
    if (phase_ != Phase::RUNNING || frame_.jump() || params_.safety.resume_after_crash <= 0.0) {
        return;
    }
    const rclcpp::Time now = steady_clock_.now();
    if (marked_ && (now - *marked_).seconds() < MARK_PERIOD) {
        return;
    }
    marked_ = now;
    const VehicleState& state = estimate_.state();
    if (!marker_->refresh({.pose_resets = pose_resets_,
                           .commanded = commanded_ && !generator_.surfacing(),
                           .ekf = estimate_.odometry().ekf,
                           .x = state.position.x(),
                           .y = state.position.y(),
                           .yaw = yaw_of(state.orientation),
                           .heading_offset = frame_.heading_offset()})) {
        RCLCPP_WARN_ONCE(get_logger(), "cannot write the run marker: a crash of this node will end the run");
    }
}

std::string SubControl::lost_estimate() const {
    if (!estimate_.odometry_fresh()) {
        return std::format("no odometry for {:.2f} s", params_.safety.odometry.thrusters_off_after);
    }
    if (!measured_.attitude) {
        return std::format("no IMU for {:.2f} s", params_.safety.imu.thrusters_off_after);
    }
    return "";
}

bool SubControl::frame_is_settled(const rclcpp::Time& now) {
    if (phase_ == Phase::RUNNING && frame_.jump()) {
        const Eigen::Vector2d origin = frame_.jump()->translation();
        RCLCPP_ERROR(get_logger(), "the state estimate jumped: its origin is now where %.2f, %.2f (%.0f deg) was",
                     origin.x(), origin.y(), yaw_of(*frame_.jump()) * 180.0 / std::numbers::pi);
        enter(Phase::REZEROING);
        request_pose_reset(now);
    }
    if (phase_ == Phase::REZEROING) {
        if (!pose_reset_over(now)) {
            // The thrust stays as it is: the references are in a frame that is gone.
            publish_thrusters(now);
            publish_status(now);
            return false;
        }
        continue_in_new_frame();
    }
    if (phase_ == Phase::ZEROING) {
        if (!reset_requested_) {
            request_pose_reset(now);
        }
        if (!pose_reset_over(now)) {
            stop_thrusters(now);
            return false;
        }
        begin_run();
    }
    return true;
}

void SubControl::request_pose_reset(const rclcpp::Time& now) {
    using robot_localization::srv::SetPose;
    reset_requested_ = now;
    reset_done_.reset();
    if (!set_pose_client_->service_is_ready()) {
        RCLCPP_WARN(get_logger(), "EKF set_pose is not available; holding the pose the estimate has");
        frame_.keep_origin();
        reset_done_ = now;
        return;
    }
    const EkfOdometry& odometry = estimate_.odometry();
    frame_.move_origin_to(odometry.state);
    auto request = std::make_shared<SetPose::Request>();
    request->pose.header.frame_id = odometry.odom_frame;
    request->pose.header.stamp = now;
    // z, roll and pitch stay, as pressure and gravity would only bring them back.
    auto& pose = request->pose.pose;
    const Vector6d held = odometry.state.pose();
    pose.pose.position.z = held[Z];
    pose.pose.orientation = tf2::toMsg(quaternion_from_rpy({held[ROLL], held[PITCH], 0.0}));
    // At a release the board may take a new zero for its depth.
    const double least = phase_ == Phase::ZEROING ? 0.5 * params_.safety.depth.z_feedback_off_above : 0.0;
    pose.covariance[14] = std::isfinite(odometry.z_variance) ? std::max(odometry.z_variance, least) : 1e6;
    set_pose_client_->async_send_request(request, [this, requested = now](rclcpp::Client<SetPose>::SharedFuture) {
        if (reset_requested_ == requested) {
            reset_done_ = this->now();
        }
    });
}

bool SubControl::pose_reset_over(const rclcpp::Time& now) {
    const std::optional<rclcpp::Time>& estimated = estimate_.odometry().stamp;
    if (reset_done_ && estimated && *estimated > *reset_done_) {
        return true;
    }
    const double waited = (now - *reset_requested_).seconds();
    if (waited >= 0.0 && waited <= POSE_RESET_TIMEOUT) {  // the simulator's clock may have gone back
        return false;
    }
    RCLCPP_WARN(get_logger(), "EKF did not confirm the pose reset; holding the pose it has");
    frame_.keep_origin();
    return true;
}

void SubControl::begin_run() {
    generator_.reset(estimate_.state().pose());
    controller_.reset();
    frame_.forget_heading();
    drop_targets();
    enter(Phase::RUNNING);
    publish_pose_reset(true);
}

void SubControl::continue_in_new_frame() {
    const Vector6d target = generator_.target();
    MotionCommand carried;
    carried.altitude = generator_.altitude();
    carried.surfacing = generator_.surfacing();
    for (const int axis : {Z, ROLL, PITCH}) {
        const bool to_target = generator_.mode(axis) == AxisMode::POSITION || (axis == Z && carried.altitude);
        carried.mode[axis] = to_target ? AxisMode::POSITION : AxisMode::HOLD;
        carried.position[axis] = target[axis];
    }
    const Vector6d pose = estimate_.state().pose();
    generator_.reset(pose);
    if (const std::string why = generator_.apply(carried, pose, estimate_.fresh_altitude()); !why.empty()) {
        RCLCPP_WARN(get_logger(), "after the pose reset, holding depth and level: %s", why.c_str());
    }
    frame_.settle(pose[YAW], estimate_.imu_heading(*estimate_.odometry().stamp));
    controller_.rotate_world(-yaw_of(frame_.origin()));
    if (hindrance_.holds()) {
        controller_.forget_level_forces();
    }
    hindrance_ = {};
    drop_targets();
    enter(Phase::RUNNING);
    publish_pose_reset(false);
    RCLCPP_INFO(get_logger(), "pose re-zeroed: %s", commanded_ ? "holding here" : "still let go");
}

void SubControl::reset_pose_callback(std_srvs::srv::Trigger::Response& response) {
    if (killed_ || !armed()) {
        response.message = "not armed: x, y and yaw are zeroed when it arms after a kill-switch release";
    } else if (phase_ != Phase::RUNNING) {
        response.message = "a pose reset is already under way";
    } else if (!failsafe_reason_.empty()) {
        response.message = "no state estimate";
    } else if (!set_pose_client_->service_is_ready()) {
        response.message = "EKF set_pose is not available";
    } else {
        enter(Phase::REZEROING);
        request_pose_reset(now());
        response.success = true;
        response.message = commanded_ ? "zeroing x, y and yaw; holding here once the EKF confirms"
                                      : "zeroing x, y and yaw; let go, so the thrusters stay off";
        RCLCPP_INFO(get_logger(), "reset_pose: zeroing x, y and yaw");
    }
}

MotionCommand SubControl::decode(const MotionSetpoint& msg) const {
    MotionCommand command;
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (msg.mode[axis] > MotionSetpoint::EFFORT) {
            throw std::invalid_argument(std::format("unknown mode {} on axis {}", msg.mode[axis], axis));
        }
        command.mode[axis] = static_cast<AxisMode>(msg.mode[axis]);
        command.position[axis] = msg.position[axis];
        command.velocity[axis] = msg.velocity[axis];
        command.effort[axis] = msg.effort[axis];
    }
    if (msg.velocity_frame > MotionSetpoint::WORLD) {
        throw std::invalid_argument(std::format("unknown velocity_frame {}", msg.velocity_frame));
    }
    if (!std::isfinite(msg.timeout) || msg.timeout < 0.0) {
        throw std::invalid_argument(std::format("timeout must be finite and non-negative, not {}", msg.timeout));
    }
    if (!(msg.speed >= 0.0 && msg.speed <= 1.0)) {
        throw std::invalid_argument(std::format("speed must be a fraction from 0 to 1, not {}", msg.speed));
    }
    command.velocity_frame = static_cast<VelocityFrame>(msg.velocity_frame);
    command.speed = msg.speed > 0.0 ? msg.speed : 1.0;
    command.altitude = msg.altitude;
    command.surfacing = msg.surfacing;
    if (msg.timeout > 0.0) {
        const double sent = std::min(now(), estimate_.stamp_of(msg.header)).seconds();
        command.expires = std::max(sent + msg.timeout, std::numeric_limits<double>::min());
    }
    return command;
}

void SubControl::motion_setpoint_callback(const MotionSetpoint& msg) {
    try {
        const MotionCommand command = decode(msg);
        if (command.lets_go()) {
            let_go();
        } else if (killed_ || !armed()) {
            reject(msg.id);
            return;
        } else if (phase_ != Phase::RUNNING) {
            RCLCPP_WARN(get_logger(), "ignoring motion_setpoint while the pose is being re-zeroed");
            return;
        } else {
            const std::string why = generator_.apply(command, estimate_.state().pose(), estimate_.fresh_altitude());
            if (!why.empty()) {
                throw std::invalid_argument(why);
            }
            warn_of_depth_limit(command);
            if (generator_.limp()) {
                let_go();
            } else {
                commanded_ = commanded_ || command.asks_for_motion();
                if (hindrance_.holds() && hindrance_.silent(now().seconds())) {
                    generator_.restart(tracked_pose());
                }
            }
        }
        acknowledge(msg.id);
    } catch (const std::invalid_argument& error) {
        RCLCPP_WARN(get_logger(), "motion_setpoint rejected: %s", error.what());
        reject(msg.id);
    }
}

void SubControl::warn_of_depth_limit(const MotionCommand& command) const {
    const double highest = -params_.safety.min_depth;
    if (command.mode[Z] == AxisMode::POSITION && !command.altitude && !command.surfacing && highest < 0.0 &&
        command.position[Z] > highest) {
        RCLCPP_WARN(get_logger(), "z = %.2f m is above safety.min_depth: stopping at %.2f m", command.position[Z],
                    highest);
    }
}

void SubControl::acknowledge(std::uint64_t id) {
    acknowledged_.id = id;
    acknowledged_.rejected = false;
}

void SubControl::reject(std::uint64_t id) { acknowledged_ = {.id = id, .rejected = true, .last_rejected_id = id}; }

void SubControl::let_go() {
    if (commanded_) {
        RCLCPP_INFO(get_logger(), "let go: no thrust until a command asks for motion");
    }
    commanded_ = false;
    controller_.reset();
    stop_thrusters(now());
    // A process that took over from this one would otherwise take hold of the vehicle.
    if (auto run = marker_->find(params_.safety.resume_after_crash)) {
        run->commanded = false;
        marker_->refresh(*run);
    }
}

void SubControl::stop_thrusters(const rclcpp::Time& now) {
    thrusters_.stop();
    hindrance_ = {};
    publish_thrusters(now);
}

Vector6d SubControl::tracked_pose() const {
    Vector6d pose = estimate_.state().pose();
    if (generator_.altitude()) {
        pose[Z] = estimate_.altitude();
    }
    return pose;
}

Eigen::Vector2d SubControl::pull() const {
    constexpr double IN_A_SECOND = 1.0;
    const ControlReference reference = generator_.reference();
    return (reference.velocity + IN_A_SECOND * (reference.position - estimate_.state().pose())).head<2>();
}

void SubControl::fly(const rclcpp::Time& now, double dt) {
    if (generator_.altitude() && !estimate_.altitude_fresh()) {
        RCLCPP_WARN(get_logger(), "lost DVL altitude: holding depth instead");
        generator_.drop_altitude(estimate_.state().position.z());
    }
    AxisFeedback feedback = choose_feedback();
    const Vector6d pose = tracked_pose();
    generator_.update(now.seconds(), dt, pose, reference_limits(pose));
    look_for_hindrance(now, pose);
    publish_expected_velocity(now);
    if (!estimate_.dvl_heard() && generator_.mode(X) != AxisMode::EFFORT) {
        // Not while the EKF only rejects the DVL: it takes it up again once it is unsure enough.
        publish_reckoned_velocity(now);
    }

    ControlReference reference = generator_.reference();
    if (hindrance_.holds() && hindrance_.silent(now.seconds())) {
        // The estimate stands still, and so must the vehicle, as it may have got free since.
        reference.velocity.head<2>().setZero();
        reference.acceleration.head<2>().setZero();
        feedback[X] = feedback[Y] = Feedback::NONE;
    }
    const Vector6d wrench = this->wrench(reference, feedback, pose[Z], dt);
    if (!wrench.allFinite()) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, "non-finite wrench: thrusters off, integrators reset");
        controller_.reset();
        stop_thrusters(now);
        return;
    }
    controller_.achieved(thrusters_.drive(wrench, dt).achieved, dt);
    publish_thrusters(now);
}

AxisFeedback SubControl::choose_feedback() {
    AxisFeedback feedback{};
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        const bool horizontal = axis == X || axis == Y;
        const bool measured = horizontal ? measured_.xy : axis != Z || measured_.z;
        const bool controllable = thrusters_.controllable()[axis];
        const bool goes = horizontal ? thrusters_.moves_straight() : measured && controllable;
        generator_.set_passive(axis, !goes);
        if (goes && controllable && generator_.mode(axis) != AxisMode::EFFORT) {
            feedback[axis] = measured ? Feedback::FULL : Feedback::INTEGRAL;
        }
    }
    return feedback;
}

ReferenceLimits SubControl::reference_limits(const Vector6d& pose) const {
    ReferenceLimits limits = limits_;
    if (params_.safety.min_depth > 0.0) {
        // A prop under the DVL must not lift the vehicle out of the water.
        limits.z_max = pose[Z] - estimate_.state().position.z() - params_.safety.min_depth;
    }
    return limits;
}

void SubControl::look_for_hindrance(const rclcpp::Time& now, const Vector6d& pose) {
    const ControlReference reference = generator_.reference();
    const bool was_held = hindrance_.holds();
    hindrance_.update(now.seconds(), pull(), wrap_angle(pose[YAW] - reference.position[YAW]), reference.velocity[YAW]);
    if (hindrance_.holds() && !was_held) {
        RCLCPP_WARN(get_logger(), "something holds the vehicle: it does not go where it is sent");
    } else if (was_held && !hindrance_.holds()) {
        controller_.forget_level_forces();
    }
}

Vector6d SubControl::wrench(const ControlReference& reference, const AxisFeedback& feedback, double pose_z, double dt) {
    VehicleState state = estimate_.state();
    state.position.z() = pose_z;
    Vector6d wrench = controller_.update(state, reference, feedback, dt);
    if (!measured_.z) {
        wrench.head<3>() += controller_.model().restoring(state.orientation).head<3>();
    }
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (generator_.mode(axis) == AxisMode::EFFORT) {
            wrench[axis] = generator_.effort(axis);
        }
    }
    return wrench;
}

}

RCLCPP_COMPONENTS_REGISTER_NODE(sub_control::SubControl)
