#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <functional>
#include <optional>
#include <string>
#include <utility>

#include "approach.hpp"
#include "detour.hpp"
#include "motion.hpp"
#include "retreat.hpp"
#include "target_frame.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2/LinearMath/Transform.hpp"

using namespace std::chrono_literals;

namespace sub_mission {

namespace {

constexpr double AIM_POSITION_TOLERANCE = 0.08;  // [m]
constexpr double MIN_FACING_DISTANCE = 1.0;      // [m]
constexpr auto RESTS_FOR = 500ms;
constexpr auto DVL_WAIT = 8s;

// Unset axes keep their targets, x and y along the frame. Failed or halted, it holds.
class Move : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {
            BT::InputPort<std::string>("frame", "odom",
                                       "odom; start: where the run began, x towards the gate; relative: from the "
                                       "current target, along its heading; or a prop's name"),
            BT::InputPort<double>("x", UNSET, "Meters forward along the frame"),
            BT::InputPort<double>("y", UNSET, "Meters left"),
            BT::InputPort<double>("z", UNSET, "Meters up; 1 m deep in odom is -1"),
            BT::InputPort<double>("yaw", UNSET, "Radians counter-clockwise; 0 in a prop's frame faces through it"),
            BT::InputPort<bool>("face", false, "Look where it is going; without yaw"),
            BT::InputPort<bool>("around", false, "Go around what stands in the way; without tool"),
            BT::InputPort<std::string>("tool", "",
                                       "Frame of the vehicle to bring there in place of base_link: dropper_0_link"),
            BT::InputPort<double>("speed", 1.0, "Fraction of sub_control's speed limits"),
            BT::InputPort<double>("tolerance", POSITION_TOLERANCE, "Meters off that count as there"),
            BT::InputPort<double>("angle_tolerance", ANGLE_TOLERANCE, "Radians off that count as there"),
            BT::InputPort<bool>("aim", false,
                                "There once the tool points within tolerance of y, z on the frame's x = 0 plane"),
            BT::InputPort<int>("settle_msec", 0, "Be there, and still, for this long"),
            BT::InputPort<double>("loose_tolerance", 0.0, "If time runs out, SUCCESS within this; 0 is FAILURE"),
            BT::InputPort<bool>("rests", false,
                                "Also there once it lies still on something within loose_tolerance: aim below that"),
            BT::InputPort<double>(
                "max_shift", 0.0,
                "FAILURE if the prop turns out to be this far from where it was; 0 follows it anywhere"),
            BT::InputPort<bool>("blind", false,
                                "Without the DVL, go on by dead reckoning, and let being there by it do"),
            BT::InputPort<int>("timeout_msec", 0, "FAILURE after this long; 0 scales it with the move"),
            BT::InputPort<bool>("optional", false, "SUCCESS whatever comes of it"),
        };
    }

    BT::NodeStatus onStart() override { return result(begin()); }
    BT::NodeStatus onRunning() override { return result(go_on()); }
    void onHalted() override { vehicle_.hold(axes_); }

   private:
    BT::NodeStatus result(const BT::NodeStatus status) const {
        return optional_ && status == BT::NodeStatus::FAILURE ? BT::NodeStatus::SUCCESS : status;
    }

    bool read_ports() {
        local_ = UNSET_POSE;
        int settle_msec = 0, timeout_msec = 0;
        const bool read_all =
            read("frame", where_) && read("x", local_[X]) && read("y", local_[Y]) && read("z", local_[Z]) &&
            read("yaw", local_[YAW]) && read("face", face_) && read("around", around_) && read("tool", tool_) &&
            read("speed", speed_) && read("tolerance", tolerance_) && read("angle_tolerance", angle_tolerance_) &&
            read("aim", aim_) && read("settle_msec", settle_msec) && read("loose_tolerance", loose_tolerance_) &&
            read("rests", rests_) && read("max_shift", max_shift_) && read("blind", blind_) &&
            read("timeout_msec", timeout_msec) && read("optional", optional_);
        settle_ = std::chrono::milliseconds(settle_msec);
        timeout_ = std::chrono::milliseconds(timeout_msec);
        return read_all;
    }

    bool is_given(const std::size_t axis) const { return std::isfinite(local_[axis]); }

    BT::NodeStatus begin() {
        if (!read_ports()) {
            return BT::NodeStatus::FAILURE;
        }
        if (!(tolerance_ > 0.0 && angle_tolerance_ > 0.0 && speed_ > 0.0 && speed_ <= 1.0)) {
            return refuse("tolerances must be above 0, and speed in (0, 1]");
        }
        const bool horizontal = is_given(X) || is_given(Y);
        face_ = face_ && !is_given(YAW) && horizontal;
        axes_ = {horizontal, horizontal, is_given(Z), false, false, is_given(YAW) || face_};
        if (std::ranges::none_of(axes_, [](const bool axis) { return axis; })) {
            return refuse("no axis to move");
        }
        if (!tool_.empty() && around_) {
            return refuse("around takes no tool");
        }
        if (!tool_.empty() && where_ == "relative") {
            return refuse("a relative move takes no tool");
        }
        around_ = around_ && horizontal;
        if (!frame_.choose(where_, mission_)) {
            RCLCPP_WARN(logger(), "%s: no %s to move to.", name().c_str(), where_.c_str());
            return BT::NodeStatus::FAILURE;
        }
        mount_.setIdentity();
        if (!tool_.empty()) {
            const tf2::Transform* found = mission_.tool(tool_);
            if (found == nullptr) {
                return BT::NodeStatus::FAILURE;
            }
            mount_ = *found;
        }
        if (horizontal) {
            keep_what_is_not_given();
        }

        heading_ = vehicle_.target(YAW);
        detour_.reset();
        retreat_.reset();
        approach_.restart(vehicle_);
        send();
        RCLCPP_INFO(logger(), "%s: to xyz=(%.2f, %.2f, %.2f) yaw=%.2f in %s", name().c_str(), tool_target_[X],
                    tool_target_[Y], tool_target_[Z], tool_target_[YAW], where_.c_str());
        checked_ = MissionClock::now();
        deadline_ = checked_ + (timeout_ > 0ms ? timeout_ : time_to_get_there() + settle_);
        unmeasured_ = 0s;
        return check();
    }

    void keep_what_is_not_given() {
        const Pose target = {vehicle_.target(X), vehicle_.target(Y), 0.0, 0.0, 0.0, vehicle_.target(YAW)};
        const Pose held = into(frame_.pose(), out_of(target, offset()));
        for (const std::size_t axis : {X, Y}) {
            local_[axis] = is_given(axis) ? local_[axis] : held[axis];
        }
    }

    MissionClock::duration time_to_get_there() const {
        const Pose& pose = vehicle_.measured();
        const double turn = axes_[YAW] ? normalize_angle(base_target_[YAW] - pose[YAW]) : 0.0;
        const double vertical = axes_[Z] ? base_target_[Z] - pose[Z] : 0.0;
        const double horizontal = around_    ? detour_.length()
                                  : axes_[X] ? std::hypot(base_target_[X] - pose[X], base_target_[Y] - pose[Y])
                                             : 0.0;
        return move_timeout(horizontal / speed_, vertical / speed_, turn / speed_);
    }

    BT::NodeStatus go_on() {
        if (retreat_.is_under_way()) {
            if (retreat_.go_on()) {
                return BT::NodeStatus::RUNNING;
            }
            vehicle_.hold(axes_);
            return BT::NodeStatus::FAILURE;
        }
        if (!frame_.follow(surroundings_, max_shift_)) {
            return fail("the " + frame_.prop() + " is not where it was");
        }
        if (has_target_moved() || (around_ && detour_.needs_another_leg({tool_target_[X], tool_target_[Y]}))) {
            send();
        }
        return check();
    }

    bool has_target_moved() const {
        const Pose moved = out_of(frame_.pose(), local_);
        const auto change = [&](const std::size_t axis) {
            return axes_[axis] ? moved[axis] - tool_target_[axis] : 0.0;
        };
        return std::hypot(change(X), change(Y), change(Z)) > std::min(RETARGET, tolerance_ / 2.0) ||
               std::fabs(normalize_angle(change(YAW))) > std::min(ANGLE_TOLERANCE, angle_tolerance_) / 2.0;
    }

    Pose offset() const {
        const tf2::Vector3& tool = mount_.getOrigin();
        return {tool.x(), tool.y(), tool.z(), 0.0, 0.0, 0.0};
    }

    void send() {
        tool_target_ = base_target_ = out_of(frame_.pose(), local_);
        if (around_) {
            const Point corner = detour_.next_corner({tool_target_[X], tool_target_[Y]});
            base_target_[X] = corner.x;
            base_target_[Y] = corner.y;
        }
        if (face_) {
            const auto [x, y] = vehicle_.place();
            const double dx = base_target_[X] - x, dy = base_target_[Y] - y;
            heading_ = std::hypot(dx, dy) > MIN_FACING_DISTANCE ? std::atan2(dy, dx) : heading_;
            local_[YAW] = heading_ - frame_.pose()[YAW];
            tool_target_[YAW] = base_target_[YAW] = heading_;
        }
        const double yaw = axes_[YAW] ? base_target_[YAW] : vehicle_.target(YAW);
        const Pose reach = out_of({0.0, 0.0, 0.0, 0.0, 0.0, yaw}, offset());
        Pose commanded = UNSET_POSE;
        for (std::size_t axis = 0; axis < axes_.size(); ++axis) {
            if (axes_[axis]) {
                base_target_[axis] -= axis <= Z ? reach[axis] : 0.0;
                commanded[axis] = base_target_[axis];
            }
        }
        id_ = vehicle_.move_to(commanded, speed_);
        still_since_.reset();
        approach_.retarget();
    }

    BT::NodeStatus check() {
        const auto now = MissionClock::now();
        const auto elapsed = now - std::exchange(checked_, now);
        const auto progress = vehicle_.progress(id_, axes_, aim_ ? AIM_POSITION_TOLERANCE : tolerance_,
                                                aim_ ? ANGLE_TOLERANCE : angle_tolerance_, blind_);
        if (progress == Vehicle::Progress::REJECTED) {
            return fail("sub_control rejected the target (its log says why)");
        }
        if (progress == Vehicle::Progress::LOST) {
            return fail("sub_control gave up the target (its log says why)");
        }
        if (!blind_ && !vehicle_.measures(axes_)) {
            return wait_for_measurement(elapsed);
        }
        unmeasured_ = 0s;
        const bool there =
            progress == Vehicle::Progress::ARRIVED && detour_.is_on_last_leg() && (!aim_ || aim_error() <= tolerance_);
        if ((there && settle_ == 0ms) || has_come_to_rest(there)) {
            return BT::NodeStatus::SUCCESS;
        }
        // Until a command is taken up, the errors are the last one's.
        if (progress != Vehicle::Progress::PENDING) {
            approach_.measure(vehicle_, axes_, tolerance_, speed_);
        }
        if (approach_.is_stuck()) {
            return get_unstuck();
        }
        return now < deadline_ ? BT::NodeStatus::RUNNING : give_up("timed out");
    }

    // The errors are guesses: neither arrived nor stuck.
    BT::NodeStatus wait_for_measurement(const MissionClock::duration elapsed) {
        unmeasured_ += elapsed;
        deadline_ += elapsed;
        approach_.restart(vehicle_);
        still_since_.reset();
        return unmeasured_ > DVL_WAIT ? fail("nothing measures where it is (no DVL, or no depth)")
                                      : BT::NodeStatus::RUNNING;
    }

    bool has_come_to_rest(const bool there) {
        if (!(there || (rests_ && is_near_enough())) || !vehicle_.is_still()) {
            still_since_.reset();
            return false;
        }
        const auto now = MissionClock::now();
        still_since_ = still_since_.value_or(now);
        return now - *still_since_ >= (there ? settle_ : RESTS_FOR);
    }

    BT::NodeStatus get_unstuck() {
        const Point end = {base_target_[X], base_target_[Y]}, obstacle = what_stopped(vehicle_, end);
        if (give_up("stuck") == BT::NodeStatus::SUCCESS) {
            return BT::NodeStatus::SUCCESS;
        }
        if (!axes_[X] && (!axes_[YAW] || vehicle_.is_surfacing())) {
            return BT::NodeStatus::FAILURE;
        }
        if (distance(vehicle_.place(), end) > POSITION_TOLERANCE) {
            RCLCPP_INFO(logger(), "%s: something stands at about %.2f, %.2f in odom.", name().c_str(), obstacle.x,
                        obstacle.y);
            mission_.surroundings.add_bump(obstacle);
        }
        retreat_.begin(end, tolerance_);
        return BT::NodeStatus::RUNNING;
    }

    // m from the move's y, z to where the tool's x axis meets the frame's x = 0 plane.
    double aim_error() const {
        const Pose& pose = vehicle_.measured();
        tf2::Quaternion attitude;
        attitude.setRPY(pose[ROLL], pose[PITCH], pose[YAW]);
        const tf2::Transform tool = tf2::Transform(attitude, {pose[X], pose[Y], pose[Z]}) * mount_;
        const tf2::Vector3 at = tool.getOrigin(), axis = tool.getBasis().getColumn(0);
        const Pose from = into(frame_.pose(), {at.x(), at.y(), at.z(), 0, 0, 0});
        const Pose along = into({0, 0, 0, 0, 0, frame_.pose()[YAW]}, {axis.x(), axis.y(), axis.z(), 0, 0, 0});
        const bool points_past_it = along[X] < 0.5 || from[X] >= 0.0;
        if (points_past_it) {
            return FAR;
        }
        const double range = -from[X] / along[X];
        const auto off = [&](const std::size_t a) {
            return from[a] + range * along[a] - (is_given(a) ? local_[a] : 0.0);
        };
        return std::hypot(off(Y), off(Z));
    }

    bool is_near_enough() const {
        return loose_tolerance_ > 0.0 && detour_.is_on_last_leg() &&
               (aim_ ? aim_error() <= loose_tolerance_
                     : vehicle_.progress(id_, axes_, loose_tolerance_, M_PI, blind_) == Vehicle::Progress::ARRIVED);
    }

    BT::NodeStatus give_up(const char* why) {
        const bool near = is_near_enough();
        RCLCPP_WARN(logger(), "%s: %s %.2f m and %.2f rad off%s%s.", name().c_str(), why, vehicle_.distance(axes_),
                    vehicle_.angle(axes_), aim_ ? std::format(", aiming {:.2f} m off", aim_error()).c_str() : "",
                    near ? ": near enough" : "");
        if (near) {
            return BT::NodeStatus::SUCCESS;
        }
        vehicle_.hold(axes_);
        return BT::NodeStatus::FAILURE;
    }

    BT::NodeStatus fail(const std::string& why) {
        RCLCPP_ERROR(logger(), "%s: %s.", name().c_str(), why.c_str());
        vehicle_.hold(axes_);
        return BT::NodeStatus::FAILURE;
    }

    std::string where_;
    std::string tool_;
    Pose local_ = UNSET_POSE;
    double speed_ = 1.0;
    double tolerance_ = 0.0;
    double angle_tolerance_ = 0.0;
    double loose_tolerance_ = 0.0;
    double max_shift_ = 0.0;
    bool face_ = false;
    bool around_ = false;
    bool aim_ = false;
    bool rests_ = false;
    bool blind_ = false;
    bool optional_ = false;
    MissionClock::duration settle_{};
    MissionClock::duration timeout_{};  // 0: scaled with the move

    Axes axes_{};
    TargetFrame frame_;
    tf2::Transform mount_;  // the tool's, in base_link
    Detour detour_{vehicle_, surroundings_};
    Approach approach_;
    Retreat retreat_{vehicle_};

    double heading_ = 0.0;  // [rad]
    Pose tool_target_{};
    Pose base_target_{};
    std::uint64_t id_ = 0;
    MissionClock::time_point deadline_;
    MissionClock::time_point checked_;
    MissionClock::duration unmeasured_{};
    std::optional<MissionClock::time_point> still_since_;
};

}

void register_move(BT::BehaviorTreeFactory& factory, Mission& mission) {
    factory.registerNodeType<Move>("Move", std::ref(mission));
}

}
