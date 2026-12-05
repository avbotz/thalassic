#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <string>

#include "nodes.hpp"
#include "sub_mission/mission_clock.hpp"

namespace {

constexpr Axes HOLD_ALL = {true, true, true, false, false, true};

BT::PortsList::value_type timeoutPort(const int default_msec, const char *description) {
    return BT::InputPort<int>("timeout_msec", default_msec, description);
}

// A frame's origin in odom: position, then roll, pitch and yaw.
Pose propOrigin(const MissionNode::Prop &prop) {
    const auto &pose = prop.pose.pose;
    // Upright: a rotation about z only.
    return {pose.position.x,
            pose.position.y,
            pose.position.z,
            0.0,
            0.0,
            2.0 * std::atan2(pose.orientation.z, pose.orientation.w)};
}

Pose toOdom(const Pose &origin, const Pose &local) {
    const double c = std::cos(origin[YAW]);
    const double s = std::sin(origin[YAW]);
    Pose odom;
    odom[X] = origin[X] + c * local[X] - s * local[Y];
    odom[Y] = origin[Y] + s * local[X] + c * local[Y];
    for (const std::size_t axis : {Z, ROLL, PITCH, YAW}) {
        odom[axis] = origin[axis] + local[axis];
    }
    return odom;
}

// Goes to a pose given in a frame and waits until sub_control reaches it. Unset axes keep their targets; x and y go
// together, so an unset one keeps where the target is along it in the frame. In a prop's frame it follows the prop's
// estimate as it changes. Holds where it is if it fails or is halted.
class Move : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {
            BT::InputPort<std::string>("frame", "odom",
                                       "odom; relative: from the current target, along its heading; or a prop's name"),
            BT::InputPort<double>("x", UNSET, "Meters forward along the frame"),
            BT::InputPort<double>("y", UNSET, "Meters left"),
            BT::InputPort<double>("z", UNSET, "Meters up; 1 m deep in odom is -1"),
            BT::InputPort<double>("altitude", UNSET, "Meters above the bottom, in place of z"),
            BT::InputPort<double>("roll", UNSET, "Radians; positive lowers the right side"),
            BT::InputPort<double>("pitch", UNSET, "Radians; positive lowers the nose"),
            BT::InputPort<double>("yaw", UNSET, "Radians counter-clockwise; 0 in a prop's frame faces through it"),
            timeoutPort(0, "FAILURE after this long; 0 scales it with the move"),
        };
    }

    BT::NodeStatus onStart() override {
        std::string frame;
        int timeout_msec = 0;
        local = UNSET_POSE;
        if (!read("frame", frame) || !read("x", local[X]) || !read("y", local[Y]) || !read("z", local[Z]) ||
            !read("altitude", altitude) || !read("roll", local[ROLL]) || !read("pitch", local[PITCH]) ||
            !read("yaw", local[YAW]) || !read("timeout_msec", timeout_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        if (std::isfinite(altitude) && (std::isfinite(local[Z]) || altitude <= 0.0)) {
            RCLCPP_ERROR(logger(), "%s: altitude must be above the bottom (> 0), and given without z.", name().c_str());
            return BT::NodeStatus::FAILURE;
        }
        const auto set = [this](const std::size_t axis) { return std::isfinite(local[axis]); };
        axes = {set(X) || set(Y), set(X) || set(Y), set(Z) || std::isfinite(altitude), set(ROLL), set(PITCH), set(YAW)};
        if (std::none_of(axes.begin(), axes.end(), [](const bool axis) { return axis; })) {
            RCLCPP_ERROR(logger(), "%s: no axis to move.", name().c_str());
            return BT::NodeStatus::FAILURE;
        }

        prop.clear();
        relative_altitude = false;
        if (frame == "odom") {
            origin = {};
        } else if (frame == "relative") {
            for (std::size_t axis = 0; axis < origin.size(); ++axis) {
                origin[axis] = vehicle.target(axis);
            }
            relative_altitude = vehicle.altitudeHeld();
        } else {
            const MissionNode::Prop *seen = mission.prop(frame);
            if (seen == nullptr) {
                RCLCPP_WARN(logger(), "%s: no %s to move to.", name().c_str(), frame.c_str());
                return BT::NodeStatus::FAILURE;
            }
            prop = frame;
            origin = propOrigin(*seen);
        }
        if (axes[X]) {
            // Where the target is in the frame.
            const double dx = vehicle.target(X) - origin[X];
            const double dy = vehicle.target(Y) - origin[Y];
            const double c = std::cos(origin[YAW]);
            const double s = std::sin(origin[YAW]);
            local[X] = set(X) ? local[X] : c * dx + s * dy;
            local[Y] = set(Y) ? local[Y] : -s * dx + c * dy;
        }

        send();
        const Pose &pose = vehicle.measured();
        double turn = 0.0;
        for (const std::size_t axis : {ROLL, PITCH, YAW}) {
            if (axes[axis]) {
                turn = std::max(turn, std::fabs(normalizeAngle(target[axis] - pose[axis])));
            }
        }
        // Altitude isn't measured here: allow for crossing the pool's 2.1 m water column.
        const double vertical = !axes[Z]                                       ? 0.0
                                : std::isfinite(altitude) || relative_altitude ? 2.1
                                                                               : target[Z] - pose[Z];
        const double horizontal = axes[X] ? std::hypot(target[X] - pose[X], target[Y] - pose[Y]) : 0.0;
        deadline = MissionClock::now() + (timeout_msec > 0 ? std::chrono::milliseconds(timeout_msec)
                                                           : moveTimeout(horizontal, vertical, turn));
        return check();
    }

    BT::NodeStatus onRunning() override {
        const MissionNode::Prop *seen = prop.empty() ? nullptr : mission.prop(prop);
        if (seen != nullptr) {
            const Pose moved = toOdom(propOrigin(*seen), local);
            const auto change = [&](const std::size_t axis) { return axes[axis] ? moved[axis] - target[axis] : 0.0; };
            const double shift = std::hypot(change(X), change(Y), change(Z));
            if (shift > RETARGET || std::fabs(normalizeAngle(change(YAW))) > ANGLE_TOLERANCE / 2.0) {
                origin = propOrigin(*seen);
                send();
            }
        }
        return check();
    }

    void onHalted() override { vehicle.hold(axes); }

   private:
    // Below the arrival tolerance, so the vehicle does not settle on an old estimate.
    static constexpr double RETARGET = 0.1;  // m

    void send() {
        target = toOdom(origin, local);
        bool as_altitude = relative_altitude;
        if (std::isfinite(altitude)) {
            target[Z] = altitude;
            as_altitude = true;
        }
        Pose commanded = UNSET_POSE;
        for (std::size_t axis = 0; axis < axes.size(); ++axis) {
            if (axes[axis]) {
                commanded[axis] = target[axis];
            }
        }
        id = vehicle.moveTo(commanded, as_altitude);
        RCLCPP_INFO(logger(), "%s: to xyz=(%.2f, %.2f, %.2f)%s rpy=(%.2f, %.2f, %.2f)", name().c_str(), commanded[X],
                    commanded[Y], commanded[Z], as_altitude ? " (z above the bottom)" : "", commanded[ROLL],
                    commanded[PITCH], commanded[YAW]);
    }

    BT::NodeStatus check() {
        switch (vehicle.progress(id, axes)) {
            case Vehicle::Progress::ARRIVED:
                return BT::NodeStatus::SUCCESS;
            case Vehicle::Progress::REJECTED:
                RCLCPP_ERROR(logger(), "%s: sub_control rejected the target (its log says why).", name().c_str());
                vehicle.hold(axes);
                return BT::NodeStatus::FAILURE;
            case Vehicle::Progress::MOVING:
                break;
        }
        if (MissionClock::now() < deadline) {
            return BT::NodeStatus::RUNNING;
        }
        const auto &error = vehicle.error;
        RCLCPP_WARN(logger(), "%s: timed out; error xyz=(%.2f, %.2f, %.2f) rpy=(%.2f, %.2f, %.2f).", name().c_str(),
                    error ? error->pos_error[0] : UNSET, error ? error->pos_error[1] : UNSET,
                    error ? error->pos_error[2] : UNSET, error ? error->att_error[0] : UNSET,
                    error ? error->att_error[1] : UNSET, error ? error->att_error[2] : UNSET);
        vehicle.hold(axes);
        return BT::NodeStatus::FAILURE;
    }

    Pose local = UNSET_POSE;
    Pose origin{};
    Pose target{};
    double altitude = UNSET;
    bool relative_altitude = false;
    std::string prop;
    Axes axes{};
    std::uint64_t id = 0;
    MissionClock::time_point deadline;
};

// Drives at a velocity along the heading while it runs: for duration_msec, or until halted. Then holds.
class Velocity : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {
            BT::InputPort<double>("x", UNSET, "Forward, m/s"),
            BT::InputPort<double>("y", UNSET, "Left, m/s"),
            BT::InputPort<double>("z", UNSET, "Up, m/s"),
            BT::InputPort<double>("roll", UNSET, "rad/s"),
            BT::InputPort<double>("pitch", UNSET, "rad/s"),
            BT::InputPort<double>("yaw", UNSET, "rad/s; positive turns left"),
            BT::InputPort<int>("duration_msec", 0, "SUCCESS after this long; 0 runs until halted"),
        };
    }

    BT::NodeStatus onStart() override {
        velocity = UNSET_POSE;
        int duration_msec = 0;
        if (!read("x", velocity[X]) || !read("y", velocity[Y]) || !read("z", velocity[Z]) ||
            !read("roll", velocity[ROLL]) || !read("pitch", velocity[PITCH]) || !read("yaw", velocity[YAW]) ||
            !read("duration_msec", duration_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        for (std::size_t axis = 0; axis < axes.size(); ++axis) {
            axes[axis] = std::isfinite(velocity[axis]);
        }
        if (std::none_of(axes.begin(), axes.end(), [](const bool axis) { return axis; }) || duration_msec < 0) {
            RCLCPP_ERROR(logger(), "%s: needs a velocity and a duration_msec of 0 or more.", name().c_str());
            return BT::NodeStatus::FAILURE;
        }
        const auto now = MissionClock::now();
        end = duration_msec > 0 ? now + std::chrono::milliseconds(duration_msec) : MissionClock::time_point::max();
        RCLCPP_INFO(logger(), "%s: xyz=(%.2f, %.2f, %.2f) rpy=(%.2f, %.2f, %.2f) for %d ms", name().c_str(),
                    velocity[X], velocity[Y], velocity[Z], velocity[ROLL], velocity[PITCH], velocity[YAW],
                    duration_msec);
        resend = now;
        return onRunning();
    }

    BT::NodeStatus onRunning() override {
        const auto now = MissionClock::now();
        if (now >= end) {
            vehicle.hold(axes);
            return BT::NodeStatus::SUCCESS;
        }
        if (now >= resend) {
            vehicle.drive(velocity);
            resend = now + RESEND;
        }
        return BT::NodeStatus::RUNNING;
    }

    void onHalted() override { vehicle.hold(axes); }

   private:
    static constexpr auto RESEND = std::chrono::milliseconds(static_cast<int>(Vehicle::STREAM_TIMEOUT * 250));

    Pose velocity = UNSET_POSE;
    Axes axes{};
    MissionClock::time_point end;
    MissionClock::time_point resend;
};

// Turns through `yaw` at `rate`, counting the measured turn. Within HANDOFF of the end it sets the final heading as a
// target, which sub_control brakes into; stopping the velocity there would overshoot.
class Spin : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {
            BT::InputPort<double>("yaw", 2.0 * M_PI, "Radians to turn; positive turns left"),
            BT::InputPort<double>("rate", 0.2, "rad/s"),
            timeoutPort(0, "FAILURE after this long; 0 scales it with the turn"),
        };
    }

    BT::NodeStatus onStart() override {
        int timeout_msec = 0;
        if (!read("yaw", turn) || !read("rate", rate) || !read("timeout_msec", timeout_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        if (!std::isfinite(turn) || !std::isfinite(rate) || rate == 0.0) {
            RCLCPP_ERROR(logger(), "%s: needs a finite yaw and a finite, non-zero rate.", name().c_str());
            return BT::NodeStatus::FAILURE;
        }
        if (std::fabs(turn) <= ANGLE_TOLERANCE) {
            return BT::NodeStatus::SUCCESS;
        }
        // Counted from the heading the vehicle was meant to have, so a series of spins doesn't drift.
        final_yaw = vehicle.target(YAW) + turn;
        last_yaw = vehicle.measured()[YAW];
        turned = 0.0;
        settling = false;
        deadline = MissionClock::now() +
                   (timeout_msec > 0 ? std::chrono::milliseconds(timeout_msec) : moveTimeout(0.0, 0.0, turn));
        RCLCPP_INFO(logger(), "%s: %.2f rad at %.2f rad/s", name().c_str(), turn, rate);
        resend = MissionClock::now();
        return onRunning();
    }

    BT::NodeStatus onRunning() override {
        const double yaw = vehicle.measured()[YAW];
        turned += normalizeAngle(yaw - last_yaw);
        last_yaw = yaw;

        if (!settling && (turn > 0.0 ? turned : -turned) >= std::fabs(turn) - HANDOFF) {
            settling = true;
            id = vehicle.moveTo({UNSET, UNSET, UNSET, UNSET, UNSET, final_yaw});
        }
        if (settling) {
            switch (vehicle.progress(id, {false, false, false, false, false, true})) {
                case Vehicle::Progress::ARRIVED:
                    return BT::NodeStatus::SUCCESS;
                case Vehicle::Progress::REJECTED:
                    RCLCPP_ERROR(logger(), "%s: sub_control rejected the heading.", name().c_str());
                    onHalted();
                    return BT::NodeStatus::FAILURE;
                case Vehicle::Progress::MOVING:
                    break;
            }
        } else if (MissionClock::now() >= resend) {
            vehicle.drive({UNSET, UNSET, UNSET, UNSET, UNSET, std::copysign(std::fabs(rate), turn)});
            resend = MissionClock::now() + RESEND;
        }

        if (MissionClock::now() >= deadline) {
            RCLCPP_WARN(logger(), "%s: timed out after %.2f of %.2f rad.", name().c_str(), turned, turn);
            onHalted();
            return BT::NodeStatus::FAILURE;
        }
        return BT::NodeStatus::RUNNING;
    }

    void onHalted() override { vehicle.hold({false, false, false, false, false, true}); }

   private:
    // Under pi, so the short way to the final heading is the spin's direction; over the braking distance at
    // sub_control's yaw limits, so it brakes rather than stops.
    static constexpr double HANDOFF = M_PI_2;
    static constexpr auto RESEND = std::chrono::milliseconds(static_cast<int>(Vehicle::STREAM_TIMEOUT * 250));

    double turn = 0.0;
    double rate = 0.0;
    double final_yaw = 0.0;
    double last_yaw = 0.0;
    double turned = 0.0;
    bool settling = false;
    std::uint64_t id = 0;
    MissionClock::time_point deadline;
    MissionClock::time_point resend;
};

// Holds x, y, z and yaw where they come to rest.
class Stop : public MissionAction<BT::SyncActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() { return {}; }

    BT::NodeStatus tick() override {
        vehicle.hold(HOLD_ALL);
        return BT::NodeStatus::SUCCESS;
    }
};

// Writes the targets (the measured pose on axes holding none) to the blackboard, e.g. to return to later.
class SavePose : public MissionAction<BT::SyncActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {BT::OutputPort<double>("x", "Odom x, m"), BT::OutputPort<double>("y", "Odom y, m"),
                BT::OutputPort<double>("yaw", "Odom yaw, rad")};
    }

    BT::NodeStatus tick() override {
        setOutput("x", vehicle.target(X));
        setOutput("y", vehicle.target(Y));
        setOutput("yaw", vehicle.target(YAW));
        return BT::NodeStatus::SUCCESS;
    }
};

}  // namespace

void registerMotionNodes(BT::BehaviorTreeFactory &factory, MissionNode &mission) {
    factory.registerNodeType<Move>("Move", std::ref(mission));
    factory.registerNodeType<Velocity>("Velocity", std::ref(mission));
    factory.registerNodeType<Spin>("Spin", std::ref(mission));
    factory.registerNodeType<Stop>("Stop", std::ref(mission));
    factory.registerNodeType<SavePose>("SavePose", std::ref(mission));
}
