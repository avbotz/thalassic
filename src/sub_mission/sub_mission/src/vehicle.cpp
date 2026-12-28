#include "sub_mission/vehicle.hpp"

#include <algorithm>
#include <utility>

#include "tf2/LinearMath/Matrix3x3.hpp"
#include "tf2/LinearMath/Quaternion.hpp"

using namespace std::chrono_literals;

namespace sub_mission {

namespace {

constexpr double STILL_SPEED = 0.03;  // [m/s]
constexpr double STILL_RATE = 0.03;   // [rad/s]
constexpr auto ERROR_FRESH = 500ms;
constexpr auto ANSWER_WAIT = 500ms;
// With less, the hull bobs until its top is wet.
constexpr double PUSH_UP = 50.0;  // [N]

}

Pose out_of(const Pose& origin, const Pose& local) {
    const double c = std::cos(origin[YAW]);
    const double s = std::sin(origin[YAW]);
    Pose pose;
    pose[X] = origin[X] + c * local[X] - s * local[Y];
    pose[Y] = origin[Y] + s * local[X] + c * local[Y];
    for (const std::size_t axis : {Z, ROLL, PITCH, YAW}) {
        pose[axis] = origin[axis] + local[axis];
    }
    return pose;
}

Pose into(const Pose& origin, const Pose& pose) {
    const double c = std::cos(origin[YAW]);
    const double s = std::sin(origin[YAW]);
    const double dx = pose[X] - origin[X];
    const double dy = pose[Y] - origin[Y];
    Pose local;
    local[X] = c * dx + s * dy;
    local[Y] = -s * dx + c * dy;
    for (const std::size_t axis : {Z, ROLL, PITCH, YAW}) {
        local[axis] = pose[axis] - origin[axis];
    }
    return local;
}

std::chrono::milliseconds move_timeout(const double horizontal, const double vertical, const double angle) {
    constexpr double SETTLE = 20.0;            // [s]
    constexpr double HORIZONTAL_SPEED = 0.15;  // [m/s]
    constexpr double VERTICAL_SPEED = 0.1;     // [m/s]
    constexpr double YAW_RATE = 0.2;           // [rad/s]
    const double seconds = SETTLE + std::fabs(horizontal) / HORIZONTAL_SPEED + std::fabs(vertical) / VERTICAL_SPEED +
                           std::fabs(angle) / YAW_RATE;
    return std::chrono::milliseconds(static_cast<std::int64_t>(seconds * 1000.0));
}

Vehicle::Vehicle(rclcpp::Node& node)
    : clock_(node.get_clock()),
      logger_(node.get_logger()),
      // One topic keeps the commands in order.
      publisher_(node.create_publisher<SetpointMsg>("motion_setpoint", 10)),
      next_id_(static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) | 1U) {}

Vehicle::SetpointMsg Vehicle::command() const {
    SetpointMsg msg;
    msg.header.stamp = clock_->now();
    msg.header.frame_id = odom_frame_;
    msg.mode.fill(SetpointMsg::KEEP);
    return msg;
}

std::uint64_t Vehicle::send(SetpointMsg msg) {
    msg.id = next_id_++;
    if (msg.mode[Z] != SetpointMsg::KEEP) {
        staying_up_ = msg.mode[Z] == SetpointMsg::EFFORT && msg.effort[Z] > 0.0;
    }
    limp_ = false;
    if (silent_) {
        return msg.id;
    }
    const bool xy = msg.mode[X] == SetpointMsg::POSITION;
    const bool yaw = msg.mode[YAW] == SetpointMsg::POSITION;
    const Pose odom = into(origin_, {msg.position[X], msg.position[Y], 0.0, 0.0, 0.0, msg.position[YAW]});
    msg.position[X] = xy ? odom[X] : 0.0;
    msg.position[Y] = xy ? odom[Y] : 0.0;
    msg.position[YAW] = yaw ? normalize_angle(odom[YAW]) : 0.0;
    last_sent_ = msg;
    last_in_step_ = MissionClock::unpaused();
    publisher_->publish(msg);
    return msg.id;
}

std::uint64_t Vehicle::move_to(const Pose& target, const double speed) {
    SetpointMsg msg = command();
    msg.speed = last_speed_ = speed;
    Pose sent = target;
    if (std::isfinite(sent[X]) || std::isfinite(sent[Y])) {
        for (const std::size_t axis : {X, Y}) {
            sent[axis] = std::isfinite(sent[axis]) ? sent[axis] : this->target(axis);
        }
        if (!std::isfinite(sent[Z]) && this->target(Z) > ceiling_) {
            sent[Z] = ceiling_;
        }
    }
    if (std::isfinite(sent[Z])) {
        const double limited = std::clamp(sent[Z], floor_, ceiling_);
        if (limited != sent[Z]) {
            RCLCPP_WARN(logger_, "z %.2f is out of bounds: %.2f instead.", sent[Z], limited);
        }
        sent[Z] = limited;
    }
    sent[YAW] = normalize_angle(sent[YAW]);
    for (std::size_t axis = 0; axis < sent.size(); ++axis) {
        if (std::isfinite(sent[axis])) {
            msg.mode[axis] = SetpointMsg::POSITION;
            msg.position[axis] = targets_[axis] = sent[axis];
        }
    }
    return send(msg);
}

std::uint64_t Vehicle::rise(const double z, const double speed) {
    SetpointMsg msg = command();
    msg.speed = last_speed_ = speed;
    msg.surfacing = true;
    msg.mode[Z] = SetpointMsg::POSITION;
    msg.position[Z] = targets_[Z] = z;
    return send(msg);
}

std::uint64_t Vehicle::stay_up() {
    SetpointMsg msg = command();
    msg.surfacing = true;
    msg.mode[Z] = SetpointMsg::EFFORT;
    msg.effort[Z] = PUSH_UP;
    targets_[Z] = pose_[Z];
    return send(msg);
}

std::uint64_t Vehicle::go_limp() {
    SetpointMsg msg = command();
    msg.mode.fill(SetpointMsg::EFFORT);
    targets_ = UNSET_POSE;
    const std::uint64_t id = send(msg);
    limp_ = true;
    return id;
}

std::uint64_t Vehicle::turn(const double rate) {
    SetpointMsg msg = command();
    msg.timeout = STREAM_TIMEOUT;
    msg.mode[YAW] = SetpointMsg::VELOCITY;
    msg.velocity[YAW] = rate;
    targets_[YAW] = UNSET;
    return send(msg);
}

std::uint64_t Vehicle::hold(const Axes& axes) {
    SetpointMsg msg = command();
    for (std::size_t axis = 0; axis < axes.size(); ++axis) {
        if (axes[axis] || ((axis == X || axis == Y) && (axes[X] || axes[Y]))) {
            // A tilt left holding would last for the rest of the run.
            const bool level = axis == ROLL || axis == PITCH;
            msg.mode[axis] = level ? SetpointMsg::POSITION : SetpointMsg::HOLD;
            targets_[axis] = level ? 0.0 : UNSET;
        }
    }
    return send(msg);
}

void Vehicle::resend() {
    if (limp_) {
        last_resend_id_ = go_limp();
        return;
    }
    SetpointMsg msg = command();
    msg.speed = last_speed_;
    msg.surfacing = is_surfacing();
    for (std::size_t axis = 0; axis < targets_.size(); ++axis) {
        if (std::isfinite(targets_[axis])) {
            msg.mode[axis] = SetpointMsg::POSITION;
            msg.position[axis] = targets_[axis];
        }
    }
    if (staying_up_) {
        msg.mode[Z] = SetpointMsg::EFFORT;
        msg.effort[Z] = PUSH_UP;
    }
    last_resend_id_ = send(msg);
}

void Vehicle::flush() { publisher_->wait_for_all_acked(1s); }

bool Vehicle::is_controlled() const { return error_ && MissionClock::unpaused() - heard_ < ERROR_FRESH; }

bool Vehicle::is_unanswered() const {
    return error_ && !is_answered() && MissionClock::unpaused() - last_in_step_ > ANSWER_WAIT;
}

Vehicle::Progress Vehicle::progress(const std::uint64_t id, const Axes& axes, const double position,
                                    const double angle_tolerance, const bool dead_reckoned) const {
    // A resend stands for every command before it.
    const std::uint64_t standing = std::max(id, last_resend_id_);
    if (error_ && error_->rejected_id == standing) {
        return Progress::REJECTED;
    }
    // An error about an earlier command would read as arrival.
    if (!error_ || error_->command_id < standing) {
        return Progress::PENDING;
    }
    for (std::size_t axis = 0; axis < axes.size(); ++axis) {
        if (axes[axis] && error_->mode[axis] != SetpointMsg::POSITION) {
            return Progress::LOST;
        }
    }
    const bool there = distance(axes) <= position && angle(axes) <= angle_tolerance;
    return there && (dead_reckoned || measures(axes)) ? Progress::ARRIVED : Progress::MOVING;
}

double Vehicle::distance(const Axes& axes) const {
    const auto off = [&](const std::size_t axis) { return error_ && axes[axis] ? error_->pos_error[axis] : 0.0; };
    return std::hypot(off(X), off(Y), off(Z));
}

double Vehicle::angle(const Axes& axes) const {
    double largest = 0.0;
    for (const std::size_t axis : {ROLL, PITCH, YAW}) {
        largest = std::max(largest, error_ && axes[axis] ? std::fabs(error_->att_error[axis - ROLL]) : 0.0);
    }
    return largest;
}

bool Vehicle::measures(const Axes& axes) const {
    return !error_ || ((!axes[X] || error_->xy_measured) && (!axes[Z] || error_->z_measured));
}

bool Vehicle::is_still() const {
    return std::hypot(velocity_[0], velocity_[1], velocity_[2]) < STILL_SPEED && std::fabs(yaw_rate_) < STILL_RATE;
}

double Vehicle::target(const std::size_t axis) const {
    return std::isfinite(targets_[axis]) ? targets_[axis] : pose_[axis];
}

void Vehicle::begin_anew() {
    targets_ = UNSET_POSE;
    last_speed_ = 1.0;
    staying_up_ = limp_ = silent_ = false;
    last_sent_ = SetpointMsg();
    last_resend_id_ = 0;
    origin_ = {};
    net_turn_ = 0.0;
    last_yaw_.reset();
}

void Vehicle::keep_between(const double floor, const double ceiling) {
    floor_ = floor;
    ceiling_ = ceiling;
}

void Vehicle::rebase(const double x, const double y, const double yaw) {
    origin_ = out_of(origin_, {x, y, 0.0, 0.0, 0.0, yaw});
    resend();
}

void Vehicle::on_odometry(const nav_msgs::msg::Odometry& msg) {
    const auto& q = msg.pose.pose.orientation;
    const auto& p = msg.pose.pose.position;
    Pose odom{p.x, p.y, p.z, 0.0, 0.0, 0.0};
    tf2::Matrix3x3(tf2::Quaternion(q.x, q.y, q.z, q.w)).getRPY(odom[ROLL], odom[PITCH], odom[YAW]);
    pose_ = in_run(odom);
    pose_[YAW] = normalize_angle(pose_[YAW]);
    net_turn_ += normalize_angle(pose_[YAW] - last_yaw_.value_or(pose_[YAW]));
    last_yaw_ = pose_[YAW];
    const auto& twist = msg.twist.twist;
    velocity_ = {twist.linear.x, twist.linear.y, twist.linear.z};
    yaw_rate_ = twist.angular.z;
    base_frame_ = msg.child_frame_id;
    odom_frame_ = msg.header.frame_id;
    odometry_stamp_ = msg.header.stamp;
}

void Vehicle::on_error(const ErrorMsg& msg) {
    heard_ = MissionClock::unpaused();
    if (msg.command_id >= last_sent_.id) {
        last_in_step_ = heard_;
    }
    error_ = msg;
}

}
