#include "sub_mission/vehicle.hpp"

#include <algorithm>

#include "tf2/LinearMath/Matrix3x3.hpp"
#include "tf2/LinearMath/Quaternion.hpp"

using namespace std::chrono_literals;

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
    last_sent = msg;
    publisher->publish(msg);
    return msg.id;
}

std::uint64_t Vehicle::moveTo(const Pose &target, const bool altitude_target) {
    SetpointMsg msg = command();
    Pose sent = target;
    if (std::isfinite(sent[X]) || std::isfinite(sent[Y])) {
        for (const std::size_t axis : {X, Y}) {
            sent[axis] = std::isfinite(sent[axis]) ? sent[axis] : this->target(axis);
        }
    }
    sent[YAW] = normalizeAngle(sent[YAW]);
    for (std::size_t axis = 0; axis < sent.size(); ++axis) {
        if (std::isfinite(sent[axis])) {
            msg.mode[axis] = SetpointMsg::POSITION;
            msg.position[axis] = sent[axis];
            targets[axis] = sent[axis];
        }
    }
    if (std::isfinite(sent[Z])) {
        msg.altitude = altitude_target;
        altitude = altitude_target;
    }
    RCLCPP_DEBUG(logger, "moveTo xyz=(%.2f, %.2f, %.2f) rpy=(%.2f, %.2f, %.2f)%s", sent[X], sent[Y], sent[Z],
                 sent[ROLL], sent[PITCH], sent[YAW], altitude_target ? " z as altitude" : "");
    return send(msg);
}

std::uint64_t Vehicle::drive(const Pose &velocity) {
    SetpointMsg msg = command();
    msg.velocity_frame = SetpointMsg::HEADING;
    msg.timeout = STREAM_TIMEOUT;
    Pose sent = velocity;
    if (std::isfinite(sent[X]) || std::isfinite(sent[Y])) {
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
    return send(msg);
}

std::uint64_t Vehicle::hold(const Axes &axes) {
    SetpointMsg msg = command();
    for (std::size_t axis = 0; axis < axes.size(); ++axis) {
        if (axes[axis] || ((axis == X || axis == Y) && (axes[X] || axes[Y]))) {
            msg.mode[axis] = SetpointMsg::HOLD;
            targets[axis] = UNSET;
        }
    }
    if (axes[Z]) {
        altitude = false;
    }
    return send(msg);
}

std::uint64_t Vehicle::stop() { return hold({true, true, true, false, false, true}); }

Vehicle::Progress Vehicle::progress(const std::uint64_t id, const Axes &axes) const {
    // An error about an earlier command would read as arrival.
    if (!error || error->command_id < id) {
        return Progress::MOVING;
    }
    if (error->command_id == id && error->command_rejected) {
        return Progress::REJECTED;
    }
    for (std::size_t axis = 0; axis < axes.size(); ++axis) {
        const bool within = axis < ROLL ? std::fabs(error->pos_error[axis]) <= POSITION_TOLERANCE
                                        : std::fabs(error->att_error[axis - ROLL]) <= ANGLE_TOLERANCE;
        if (axes[axis] && !within) {
            return Progress::MOVING;
        }
    }
    return Progress::ARRIVED;
}

double Vehicle::target(const std::size_t axis) const {
    return std::isfinite(targets[axis]) ? targets[axis] : pose[axis];
}

void Vehicle::onOdometry(const nav_msgs::msg::Odometry &msg) {
    // ZYX Euler angles, as MotionSetpoint takes them.
    const auto &q = msg.pose.pose.orientation;
    const auto &p = msg.pose.pose.position;
    pose[X] = p.x;
    pose[Y] = p.y;
    pose[Z] = p.z;
    tf2::Matrix3x3(tf2::Quaternion(q.x, q.y, q.z, q.w)).getRPY(pose[ROLL], pose[PITCH], pose[YAW]);
}

void Vehicle::onError(const ErrorMsg &msg) { error = msg; }

void Vehicle::onRelease() {
    targets = UNSET_POSE;
    altitude = false;
}

void Vehicle::flush() { publisher->wait_for_all_acked(1s); }
