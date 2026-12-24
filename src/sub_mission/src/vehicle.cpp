#include "sub_mission/vehicle.hpp"

#include <algorithm>
#include <utility>

#include "tf2/LinearMath/Matrix3x3.hpp"
#include "tf2/LinearMath/Quaternion.hpp"

using namespace std::chrono_literals;

namespace {

constexpr double STILL_SPEED = 0.03;  // m/s
constexpr double STILL_RATE = 0.03;   // rad/s
constexpr auto ERROR_FRESH = 500ms;
constexpr auto ANSWER_WAIT = 500ms;
constexpr std::size_t MAX_REFUSALS = 16;
// Half of what there is. Any less and the hull, let go from being pushed up with all of it, bobs until its top is wet.
constexpr double PUSH_UP = 50.0;  // N
// Braking from sub_control's vertical speed limit covers about what the vehicle moves in this long.
constexpr double BRAKING_S = 1.0;

}  // namespace

Pose outOf(const Pose &origin, const Pose &local) {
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

Pose into(const Pose &origin, const Pose &pose) {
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

std::chrono::milliseconds moveTimeout(const double horizontal, const double vertical, const double angle) {
    constexpr double SETTLE_S = 20.0;
    constexpr double HORIZONTAL_SPEED = 0.15;  // m/s
    constexpr double VERTICAL_SPEED = 0.1;     // m/s
    constexpr double YAW_RATE = 0.2;           // rad/s
    const double seconds = SETTLE_S + std::fabs(horizontal) / HORIZONTAL_SPEED + std::fabs(vertical) / VERTICAL_SPEED +
                           std::fabs(angle) / YAW_RATE;
    return std::chrono::milliseconds(static_cast<std::int64_t>(seconds * 1000.0));
}

Vehicle::Vehicle(rclcpp::Node &node)
    : clock(node.get_clock()),
      logger(node.get_logger()),
      // One topic for every command, so sub_control applies them in the order sent.
      publisher(node.create_publisher<SetpointMsg>("motion_setpoint", 10)),
      next_id(static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) | 1U) {}

Vehicle::SetpointMsg Vehicle::command() const {
    SetpointMsg msg;
    msg.header.stamp = clock->now();
    msg.mode.fill(SetpointMsg::KEEP);
    return msg;
}

std::uint64_t Vehicle::send(SetpointMsg msg) {
    msg.id = next_id++;
    if (msg.mode[Z] != SetpointMsg::KEEP) {
        staying_up = msg.mode[Z] == SetpointMsg::EFFORT && msg.effort[Z] > 0.0;
    }
    limp = false;
    if (silent) {
        return msg.id;
    }
    const bool xy = msg.mode[X] == SetpointMsg::POSITION;
    const bool yaw = msg.mode[YAW] == SetpointMsg::POSITION;
    const Pose odom = into(origin, {msg.position[X], msg.position[Y], 0.0, 0.0, 0.0, msg.position[YAW]});
    msg.position[X] = xy ? odom[X] : 0.0;
    msg.position[Y] = xy ? odom[Y] : 0.0;
    msg.position[YAW] = yaw ? normalizeAngle(odom[YAW]) : 0.0;
    last_sent = msg;
    in_step = MissionClock::unpaused();
    publisher->publish(msg);
    if (on_sent) {
        on_sent(msg);
    }
    return msg.id;
}

double Vehicle::withinLimits(const double z, const bool altitude_target) const {
    const double limited = altitude_target ? std::max(z, MIN_ALTITUDE) : std::clamp(z, floor, ceiling);
    if (limited != z) {
        RCLCPP_WARN(logger, "%s %.2f is out of bounds: %.2f instead.", altitude_target ? "Altitude" : "z", z, limited);
    }
    return limited;
}

std::uint64_t Vehicle::moveTo(const Pose &target, const bool altitude_target, const double speed) {
    SetpointMsg msg = command();
    msg.speed = pace = speed;
    Pose sent = target;
    if (std::isfinite(sent[X]) || std::isfinite(sent[Y])) {
        for (const std::size_t axis : {X, Y}) {
            sent[axis] = std::isfinite(sent[axis]) ? sent[axis] : this->target(axis);
        }
        // From the surface, dive on the way.
        if (!std::isfinite(sent[Z]) && !altitude && this->target(Z) > ceiling) {
            sent[Z] = ceiling;
        }
    }
    if (std::isfinite(sent[Z])) {
        sent[Z] = withinLimits(sent[Z], altitude_target);
        msg.altitude = altitude_target;
        altitude = altitude_target;
    }
    sent[YAW] = normalizeAngle(sent[YAW]);
    for (std::size_t axis = 0; axis < sent.size(); ++axis) {
        if (std::isfinite(sent[axis])) {
            msg.mode[axis] = SetpointMsg::POSITION;
            msg.position[axis] = sent[axis];
            targets[axis] = sent[axis];
        }
    }
    return send(msg);
}

std::uint64_t Vehicle::rise(const double z, const double speed) {
    SetpointMsg msg = command();
    msg.speed = pace = speed;
    msg.surfacing = true;
    msg.mode[Z] = SetpointMsg::POSITION;
    msg.position[Z] = targets[Z] = z;
    altitude = false;
    return send(msg);
}

std::uint64_t Vehicle::stayUp() {
    SetpointMsg msg = command();
    msg.surfacing = true;
    msg.mode[Z] = SetpointMsg::EFFORT;
    msg.effort[Z] = PUSH_UP;
    targets[Z] = pose[Z];
    altitude = false;
    return send(msg);
}

std::uint64_t Vehicle::goLimp() {
    SetpointMsg msg = command();
    msg.mode.fill(SetpointMsg::EFFORT);
    targets = UNSET_POSE;
    altitude = false;
    const std::uint64_t id = send(msg);
    limp = true;
    return id;
}

std::uint64_t Vehicle::drive(const Pose &velocities) {
    SetpointMsg msg = command();
    msg.velocity_frame = SetpointMsg::HEADING;
    msg.timeout = STREAM_TIMEOUT;
    Pose sent = velocities;
    const bool xy = std::isfinite(sent[X]) || std::isfinite(sent[Y]);
    if (xy) {
        sent[X] = std::isfinite(sent[X]) ? sent[X] : 0.0;
        sent[Y] = std::isfinite(sent[Y]) ? sent[Y] : 0.0;
    }
    for (std::size_t axis = 0; axis < sent.size(); ++axis) {
        if (std::isfinite(sent[axis])) {
            msg.mode[axis] = SetpointMsg::VELOCITY;
            msg.velocity[axis] = sent[axis];
            targets[axis] = UNSET;
        }
    }
    if (std::isfinite(sent[Z])) {
        altitude = false;
    }
    // About to pass a limit, or moving sideways at the surface: hold z at the limit instead.
    const double ahead = pose[Z] + velocity[Z] * BRAKING_S;
    const bool sinking = sent[Z] < 0.0 && ahead < floor;
    const bool climbing = sent[Z] > 0.0 && ahead > ceiling;
    const bool sideways = xy && !std::isfinite(sent[Z]) && !altitude && target(Z) > ceiling;
    if (sinking || climbing || sideways) {
        msg.mode[Z] = SetpointMsg::POSITION;
        msg.position[Z] = targets[Z] = sinking ? floor : ceiling;
        msg.velocity[Z] = 0.0;
    }
    return send(msg);
}

std::uint64_t Vehicle::hold(const Axes &axes) {
    SetpointMsg msg = command();
    for (std::size_t axis = 0; axis < axes.size(); ++axis) {
        if (axes[axis] || ((axis == X || axis == Y) && (axes[X] || axes[Y]))) {
            // A tilt left holding would last for the rest of the run.
            const bool level = axis == ROLL || axis == PITCH;
            msg.mode[axis] = level ? SetpointMsg::POSITION : SetpointMsg::HOLD;
            targets[axis] = level ? 0.0 : UNSET;
        }
    }
    if (axes[Z]) {
        altitude = false;
    }
    return send(msg);
}

std::uint64_t Vehicle::stop() { return hold({true, true, true, true, true, true}); }

void Vehicle::resend() {
    if (limp) {
        resent = goLimp();
        return;
    }
    SetpointMsg msg = command();
    msg.speed = pace;
    msg.altitude = altitude;
    msg.surfacing = surfacing();
    for (std::size_t axis = 0; axis < targets.size(); ++axis) {
        if (std::isfinite(targets[axis])) {
            msg.mode[axis] = SetpointMsg::POSITION;
            msg.position[axis] = targets[axis];
        }
    }
    if (staying_up) {
        msg.mode[Z] = SetpointMsg::EFFORT;
        msg.effort[Z] = PUSH_UP;
    }
    resent = send(msg);
}

bool Vehicle::unanswered() const { return error && !answered() && MissionClock::unpaused() - in_step > ANSWER_WAIT; }

bool Vehicle::refused(const std::uint64_t id) const {
    return std::ranges::any_of(refusals, [&](const Refusal &r) { return r.first <= id && id <= r.last; });
}

Vehicle::Progress Vehicle::progress(const std::uint64_t id, const Axes &axes, const double position,
                                    const double angle_tolerance, const bool dead_reckoned) const {
    // A resend stands for every command before it.
    const std::uint64_t standing = std::max(id, resent);
    if (refused(standing)) {
        return Progress::REJECTED;
    }
    // An error about an earlier command would read as arrival.
    if (!error || error->command_id < standing) {
        return Progress::PENDING;
    }
    // sub_control gives no error on an axis it is not bringing to a target, which would read as arrival too.
    for (std::size_t axis = 0; axis < axes.size(); ++axis) {
        if (axes[axis] && error->mode[axis] != SetpointMsg::POSITION) {
            return Progress::LOST;
        }
    }
    if (axes[Z] && error->altitude != altitude) {
        return Progress::LOST;
    }
    const bool there = distance(axes) <= position && angle(axes) <= angle_tolerance;
    return there && (dead_reckoned || measures(axes)) ? Progress::ARRIVED : Progress::MOVING;
}

double Vehicle::distance(const Axes &axes) const {
    const auto off = [&](const std::size_t axis) { return error && axes[axis] ? error->pos_error[axis] : 0.0; };
    return std::hypot(off(X), off(Y), off(Z));
}

double Vehicle::angle(const Axes &axes) const {
    double largest = 0.0;
    for (const std::size_t axis : {ROLL, PITCH, YAW}) {
        largest = std::max(largest, error && axes[axis] ? std::fabs(error->att_error[axis - ROLL]) : 0.0);
    }
    return largest;
}

bool Vehicle::measures(const Axes &axes) const {
    return !error || ((!axes[X] || error->xy_measured) && (!axes[Z] || error->altitude || error->z_measured));
}

bool Vehicle::still() const {
    return std::hypot(velocity[0], velocity[1], velocity[2]) < STILL_SPEED && std::fabs(yaw_rate) < STILL_RATE;
}

bool Vehicle::controlled() const { return error && MissionClock::unpaused() - heard < ERROR_FRESH; }

double Vehicle::target(const std::size_t axis) const {
    return std::isfinite(targets[axis]) ? targets[axis] : pose[axis];
}

void Vehicle::onOdometry(const nav_msgs::msg::Odometry &msg) {
    // ZYX Euler angles, as MotionSetpoint takes them.
    const auto &q = msg.pose.pose.orientation;
    const auto &p = msg.pose.pose.position;
    Pose odom{p.x, p.y, p.z, 0.0, 0.0, 0.0};
    tf2::Matrix3x3(tf2::Quaternion(q.x, q.y, q.z, q.w)).getRPY(odom[ROLL], odom[PITCH], odom[YAW]);
    const double before = pose[YAW];
    pose = inRun(odom);
    pose[YAW] = normalizeAngle(pose[YAW]);
    net_turn += std::exchange(counting, true) ? normalizeAngle(pose[YAW] - before) : 0.0;
    const auto &twist = msg.twist.twist;
    velocity = {twist.linear.x, twist.linear.y, twist.linear.z};
    yaw_rate = twist.angular.z;
    base_frame = msg.child_frame_id;
    odometry_stamp = rclcpp::Time(msg.header.stamp, RCL_ROS_TIME);
}

void Vehicle::onError(const ErrorMsg &msg) {
    heard = MissionClock::unpaused();
    if (msg.command_id >= last_sent.id) {
        in_step = heard;
    }
    // Every command since the last error up to the one rejected may be it. That errs on the safe side: a move that is
    // called rejected holds, one that is not would take the old target's small error for arrival.
    if (msg.command_id > judged) {
        if (msg.rejected_id > judged) {
            refusals.push_back({judged + 1, msg.rejected_id});
            if (refusals.size() > MAX_REFUSALS) {
                refusals.pop_front();
            }
        }
        judged = msg.command_id;
    }
    error = msg;
}

void Vehicle::onNewRun() {
    targets = UNSET_POSE;
    altitude = false;
    staying_up = false;
    limp = false;
    origin = {};
    net_turn = 0.0;
    counting = false;
}

void Vehicle::onRebase(const double x, const double y, const double yaw) {
    origin = outOf(origin, {x, y, 0.0, 0.0, 0.0, yaw});
    resend();
}

void Vehicle::flush() { publisher->wait_for_all_acked(1s); }
