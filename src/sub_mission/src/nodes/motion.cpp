#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "nodes.hpp"
#include "sub_mission/mission_clock.hpp"
#include "sub_mission/route.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2/LinearMath/Transform.hpp"

using namespace std::chrono_literals;

namespace {

constexpr double FAR = std::numeric_limits<double>::infinity();
constexpr Axes HORIZONTAL = {true, true, false, false, false, false};

// A vehicle that gets no closer by this much in STUCK_AFTER is up against something. Far from its target it has to do
// better: one that slides along what it is up against still makes a little way.
constexpr double PROGRESS = 0.05;         // m
constexpr double FAR_PROGRESS = 0.4;      // m, at full speed
constexpr double FAR_OFF = 1.0;           // m
constexpr double CLOSE_BY = 0.1;          // m: the last centimeters may take longer
constexpr double ANGLE_PROGRESS = 0.052;  // rad, 3 deg
constexpr auto STUCK_AFTER = 8s;
// Room between the middle of the hull, which is 0.36 m to a side and 0.6 m to a corner, and what it goes around: this
// does not fit between two poles of the slalom, nor through the gate.
constexpr double NARROW = 0.8;  // m
// Well before a streamed velocity runs out.
constexpr auto RESEND = std::chrono::milliseconds(static_cast<int>(Vehicle::STREAM_TIMEOUT * 250));

BT::PortsList::value_type timeoutPort(const int default_msec, const char *description) {
    return BT::InputPort<int>("timeout_msec", default_msec, description);
}

Point here(const Vehicle &vehicle) { return {vehicle.measured()[X], vehicle.measured()[Y]}; }

// Where the pole must be that stopped the vehicle on its way to `target`, as long as that is still commanded. Beside
// the middle of the hull it has turned the vehicle towards its side: so 58 of 60 times that it was by 0.2 rad or more,
// going ahead in recorded runs of the simulator. Of 87 poles in there this was 0.08 m off for half, and more than 0.4 m
// for 8.
Point whatStopped(const Vehicle &vehicle, const Point &target) {
    constexpr double END = 0.46, SIDE = 0.35;      // m from the hull's middle
    constexpr double BESIDE = 0.25, TURNED = 0.3;  // m to the side, for having been turned by so many rad or more
    const auto [x, y] = here(vehicle);
    const double heading = vehicle.measured()[YAW], sent = vehicle.target(YAW);
    // It was going ahead, astern or to a side, as it was heading before.
    const double way = std::round(normalizeAngle(std::atan2(target.y - y, target.x - x) - sent) / M_PI_2) * M_PI_2;
    const double along = std::fabs(std::cos(way)) > 0.5 ? END : SIDE;
    const double beside = BESIDE * std::clamp(normalizeAngle(heading - sent) / TURNED, -1.0, 1.0);
    const double c = std::cos(heading + way), s = std::sin(heading + way);
    return {x + c * along - s * beside, y + s * along + c * beside};
}

// Goes to a pose given in a frame and waits until sub_control reaches it. Unset axes keep their targets; x and y go
// together, so an unset one keeps where the target is along it in the frame. In a prop's frame it follows the prop's
// estimate as it changes. Holds where it is if it fails or is halted; if it is stuck, a little back from where it was
// going, or else straight astern, off what it lies on, and without turning any further, so that what comes next is free
// to move.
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
            BT::InputPort<double>("altitude", UNSET, "Meters above the bottom, in place of z"),
            BT::InputPort<double>("roll", UNSET, "Radians; positive lowers the right side"),
            BT::InputPort<double>("pitch", UNSET, "Radians; positive lowers the nose"),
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
            timeoutPort(0, "FAILURE after this long; 0 scales it with the move"),
        };
    }

    BT::NodeStatus onStart() override {
        std::string where, tool;
        int timeout_msec = 0;
        int settle_msec = 0;
        local = UNSET_POSE;
        if (!read("frame", where) || !read("x", local[X]) || !read("y", local[Y]) || !read("z", local[Z]) ||
            !read("altitude", altitude) || !read("roll", local[ROLL]) || !read("pitch", local[PITCH]) ||
            !read("yaw", local[YAW]) || !read("face", face) || !read("around", around) || !read("tool", tool) ||
            !read("speed", speed) || !read("tolerance", tolerance) || !read("angle_tolerance", angle_tolerance) ||
            !read("aim", aim) || !read("settle_msec", settle_msec) || !read("loose_tolerance", loose_tolerance) ||
            !read("rests", rests) || !read("max_shift", max_shift) || !read("blind", blind) ||
            !read("timeout_msec", timeout_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        if (std::isfinite(altitude) && (std::isfinite(local[Z]) || altitude <= 0.0)) {
            return refuse("altitude must be above the bottom (> 0), and given without z");
        }
        if (!(tolerance > 0.0 && angle_tolerance > 0.0 && speed > 0.0 && speed <= 1.0)) {
            return refuse("tolerances must be above 0, and speed in (0, 1]");
        }
        const auto set = [this](const std::size_t axis) { return std::isfinite(local[axis]); };
        face = face && !set(YAW) && (set(X) || set(Y));
        axes = {set(X) || set(Y), set(X) || set(Y), set(Z) || std::isfinite(altitude),
                set(ROLL),        set(PITCH),       set(YAW) || face};
        if (std::none_of(axes.begin(), axes.end(), [](const bool axis) { return axis; })) {
            return refuse("no axis to move");
        }

        if (around && !tool.empty()) {
            return refuse("around takes no tool");
        }
        around = around && axes[X];
        way.clear();

        prop.clear();
        relative_altitude = false;
        frame = {};
        if (where == "start") {
            const double heading = mission.parameters.start_heading;
            frame[YAW] = std::isfinite(heading) ? heading : 0.0;
        } else if (where == "relative") {
            for (std::size_t axis = 0; axis < frame.size(); ++axis) {
                frame[axis] = vehicle.target(axis);
            }
            relative_altitude = vehicle.altitudeHeld();
        } else if (where != "odom") {
            const Prop *known = mission.prop(where);
            if (known == nullptr) {
                RCLCPP_WARN(logger(), "%s: no %s to move to.", name().c_str(), where.c_str());
                return BT::NodeStatus::FAILURE;
            }
            prop = where;
            prop_id = known->id;
            frame = first = origin(*known);
        }
        mount.setIdentity();
        if (!tool.empty()) {
            if (where == "relative") {
                return refuse("a relative move takes no tool");
            }
            const tf2::Transform *found = mission.tool(tool);
            if (found == nullptr) {
                return BT::NodeStatus::FAILURE;
            }
            mount = *found;
        }
        if (axes[X]) {
            // Where the target, with the tool on it, is in the frame.
            const Pose held = into(
                frame, outOf({vehicle.target(X), vehicle.target(Y), 0.0, 0.0, 0.0, vehicle.target(YAW)}, offset()));
            local[X] = set(X) ? local[X] : held[X];
            local[Y] = set(Y) ? local[Y] : held[Y];
        }

        heading = vehicle.target(YAW);
        countAnew(MissionClock::now());
        send();
        RCLCPP_INFO(logger(), "%s: to xyz=(%.2f, %.2f, %.2f) yaw=%.2f in %s", name().c_str(), there[X], there[Y],
                    std::isfinite(altitude) ? altitude : there[Z], there[YAW], where.c_str());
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
        const double horizontal = around    ? length(here(vehicle), way)
                                  : axes[X] ? std::hypot(target[X] - pose[X], target[Y] - pose[Y])
                                            : 0.0;
        settle = std::chrono::milliseconds(settle_msec);
        checked = MissionClock::now();
        deadline =
            checked + (timeout_msec > 0 ? std::chrono::milliseconds(timeout_msec)
                                        : moveTimeout(horizontal / speed, vertical / speed, turn / speed) + settle);
        unmeasured = 0s;
        backing = false;
        return check();
    }

    BT::NodeStatus onRunning() override {
        if (backing) {
            const auto progress = vehicle.progress(id, HORIZONTAL);
            const bool moving = progress == Vehicle::Progress::PENDING || progress == Vehicle::Progress::MOVING;
            if (moving && MissionClock::now() < deadline) {
                return BT::NodeStatus::RUNNING;
            }
            if (!astern && vehicle.distance(HORIZONTAL) > BACK_OFF / 2.0) {
                // Caught. A pole between the plates of the frame only comes out the way it went in.
                return backAstern();
            }
            vehicle.hold(axes);
            return BT::NodeStatus::FAILURE;
        }
        const Prop *known = prop.empty() ? nullptr : mission.prop(prop);
        // Lost from sight, only the course map's word is left of it (id 0): where it was last seen is better.
        if (known != nullptr && (known->id != 0 || prop_id == 0)) {
            const Pose now = origin(*known);
            const auto apart = [&](const Pose &before) {
                return std::hypot(now[X] - before[X], now[Y] - before[Y], now[Z] - before[Z]);
            };
            // Another track under the same name is another object, unless it is where the last one was. From the map
            // to the first sighting (0 to an id) it is the same one, measured.
            const bool other = known->id != prop_id && prop_id != 0 && apart(frame) > SAME_PROP;
            if (other || (max_shift > 0.0 && apart(first) > max_shift)) {
                return fail("the " + prop + " is not where it was");
            }
            prop_id = known->id;
            frame = now;
            const Pose moved = outOf(frame, local);
            // An altitude does not depend on the prop, and is NaN here.
            const auto change = [&](const std::size_t axis) {
                return axes[axis] && std::isfinite(moved[axis]) ? moved[axis] - there[axis] : 0.0;
            };
            if (std::hypot(change(X), change(Y), change(Z)) > std::min(RETARGET, tolerance / 2.0) ||
                std::fabs(normalizeAngle(change(YAW))) > std::min(ANGLE_TOLERANCE, angle_tolerance) / 2.0) {
                send();
            }
        }
        if (around && MissionClock::now() - planned > PLAN_EVERY) {
            // The next leg may be clear by now, or something may have come into view on this one.
            planned = MissionClock::now();
            const std::vector<Point> now = wayWith(room);
            const bool last_leg = now.size() == 1 && way.size() > 1;
            if (now.empty() || last_leg || distance(now.front(), {target[X], target[Y]}) > RETARGET) {
                send();
            } else {
                way = now;
            }
        }
        return check();
    }

    void onHalted() override { vehicle.hold(axes); }

   private:
    static constexpr double RETARGET = 0.1;  // m
    static constexpr double DOUBT = 0.5;     // m
    static constexpr auto PLAN_EVERY = 250ms;
    // Closer than this there is no way to look along.
    static constexpr double FACE_FROM = 1.0;  // m
    static constexpr double SAME_PROP = 0.5;  // m
    static constexpr auto RESTS_FOR = 500ms;
    // An aim may be right from a little off the spot.
    static constexpr double AIM_POSITION = 0.08;  // m
    // How long to wait for the DVL to find the bottom again.
    static constexpr auto DVL_WAIT = 8s;
    static constexpr double BACK_OFF = 0.5;   // m
    static constexpr double RISE_OFF = 0.15;  // m
    static constexpr auto BACK_OFF_LIMIT = 5s;

    Pose offset() const {
        const tf2::Vector3 &tool = mount.getOrigin();
        return {tool.x(), tool.y(), tool.z(), 0.0, 0.0, 0.0};
    }

    // The way there past what stands in between, with `beside` for room, or less where it ends. None if there is no
    // such way.
    std::vector<Point> wayWith(const double beside) const {
        const Point end = {there[X], there[Y]};
        std::vector<Obstacle> obstacles = mission.obstacles(beside, beside > NARROW ? DOUBT : 0.0);
        for (Obstacle &one : obstacles) {
            one.berth = std::min(one.berth, std::max(one.radius + NARROW, 0.8 * distance(one.at, end)));
        }
        return route(here(vehicle), end, obstacles);
    }

    // The widest berth that costs a small detour at most: by the way home, odometry may be half a meter off.
    void chooseWay() {
        room = NARROW;
        way = wayWith(room);
        if (way.empty()) {
            way = {{there[X], there[Y]}};
            return;
        }
        const double enough = 1.25 * length(here(vehicle), way) + 1.0;
        for (const double wider : {3.0, 2.0, 1.4, 1.0}) {
            const std::vector<Point> found = wayWith(wider);
            if (!found.empty() && length(here(vehicle), found) < enough) {
                room = wider;
                way = found;
                return;
            }
        }
    }

    void send() {
        there = target = outOf(frame, local);
        if (around) {
            if (way.empty() || (way = wayWith(room)).empty()) {
                chooseWay();
            }
            target[X] = way.front().x;
            target[Y] = way.front().y;
        }
        if (face) {
            const double dx = target[X] - vehicle.measured()[X];
            const double dy = target[Y] - vehicle.measured()[Y];
            heading = std::hypot(dx, dy) > FACE_FROM ? std::atan2(dy, dx) : heading;
            local[YAW] = heading - frame[YAW];
            there[YAW] = target[YAW] = heading;
        }
        bool as_altitude = relative_altitude;
        if (std::isfinite(altitude)) {
            target[Z] = altitude;
            as_altitude = true;
        }
        const double yaw = axes[YAW] ? target[YAW] : vehicle.target(YAW);
        const Pose reach = outOf({0.0, 0.0, 0.0, 0.0, 0.0, yaw}, offset());
        Pose commanded = UNSET_POSE;
        for (std::size_t axis = 0; axis < axes.size(); ++axis) {
            if (axes[axis]) {
                target[axis] -= axis <= Z ? reach[axis] : 0.0;
                commanded[axis] = target[axis];
            }
        }
        id = vehicle.moveTo(commanded, as_altitude, speed);
        still_since.reset();
        to_go = to_turn = FAR;
    }

    BT::NodeStatus check() {
        const auto now = MissionClock::now();
        const auto elapsed = now - std::exchange(checked, now);
        const auto progress =
            vehicle.progress(id, axes, aim ? AIM_POSITION : tolerance, aim ? ANGLE_TOLERANCE : angle_tolerance, blind);
        if (progress == Vehicle::Progress::REJECTED) {
            return fail("sub_control rejected the target (its log says why)");
        }
        if (progress == Vehicle::Progress::LOST) {
            return fail("sub_control gave up the target (its log says why)");
        }
        if (!blind && !vehicle.measures(axes)) {
            // Its errors are guesses: neither arrived nor stuck.
            unmeasured += elapsed;
            deadline += elapsed;
            countAnew(now);
            still_since.reset();
            return unmeasured > DVL_WAIT ? fail("nothing measures where it is (no DVL, or no depth)")
                                         : BT::NodeStatus::RUNNING;
        }
        unmeasured = 0s;

        const bool there = progress == Vehicle::Progress::ARRIVED && way.size() < 2 && (!aim || miss() <= tolerance);
        if (there && settle == 0ms) {
            return BT::NodeStatus::SUCCESS;
        }
        if ((there || (rests && nearEnough())) && vehicle.still()) {
            still_since = still_since.value_or(now);
            if (now - *still_since >= (there ? settle : RESTS_FOR)) {
                return BT::NodeStatus::SUCCESS;
            }
        } else {
            still_since.reset();
        }

        // Until a command is taken up, the errors are the last one's.
        if (progress != Vehicle::Progress::PENDING) {
            const double distance = vehicle.distance(axes);
            const double angle = vehicle.angle(axes);
            // What counts is how much closer it comes to wherever it was sent last. One that is held may be sent one
            // way after another, as long as there is none out of there: that is no progress.
            gone += std::isfinite(to_go) ? to_go - distance : 0.0;
            turned += std::isfinite(to_turn) ? to_turn - angle : 0.0;
            to_go = distance;
            to_turn = angle;
            // Only the deadline ends the last bit of it.
            const bool close =
                distance <= std::clamp(tolerance, CLOSE_BY, POSITION_TOLERANCE) && angle <= ANGLE_TOLERANCE;
            const double step = distance > FAR_OFF ? std::max(PROGRESS, FAR_PROGRESS * speed) : PROGRESS;
            const Pose &pose = vehicle.measured();
            const double moved =
                std::hypot(pose[X] - counted_from[X], pose[Y] - counted_from[Y], pose[Z] - counted_from[Z]);
            // To and fro, or turning from one way to the other, it is still held.
            if (close || (gone > step && moved > step) || (distance <= POSITION_TOLERANCE && turned > ANGLE_PROGRESS)) {
                countAnew(now);
            }
        }
        if (now - progressed > STUCK_AFTER) {
            const Point end = {target[X], target[Y]}, obstacle = whatStopped(vehicle, end);
            const BT::NodeStatus result = giveUp("stuck");
            const bool sideways = axes[X] || (axes[YAW] && !vehicle.surfacing());
            if (result == BT::NodeStatus::FAILURE && sideways) {
                if (distance(here(vehicle), end) > POSITION_TOLERANCE) {
                    // Moves that go around things will now go around this.
                    RCLCPP_INFO(logger(), "%s: something stands at about %.2f, %.2f in odom.", name().c_str(),
                                obstacle.x, obstacle.y);
                    mission.bumps.push_back(obstacle);
                }
                return backOff();
            }
            return result;
        }
        return now < deadline ? BT::NodeStatus::RUNNING : giveUp("timed out");
    }

    void countAnew(const MissionClock::time_point now) {
        gone = turned = 0.0;
        counted_from = vehicle.measured();
        progressed = now;
    }

    BT::NodeStatus backOff() {
        const Pose &pose = vehicle.measured();
        const double dx = axes[X] ? target[X] - pose[X] : 0.0;
        const double dy = axes[X] ? target[Y] - pose[Y] : 0.0;
        backing = true;
        astern = false;
        // If something keeps it from its depth as well, that is what it lies on, or under.
        const double kept = vehicle.target(Z) - pose[Z];
        clear_z = std::fabs(kept) > PROGRESS && !vehicle.altitudeHeld() && !vehicle.surfacing()
                      ? pose[Z] - std::copysign(RISE_OFF, kept)
                      : UNSET;
        if (std::hypot(dx, dy) < tolerance) {
            return backAstern();  // it was the turn that something is in the way of
        }
        const double back = BACK_OFF / std::max(std::hypot(dx, dy), BACK_OFF);
        return backTo(pose[X] - back * dx, pose[Y] - back * dy);
    }

    BT::NodeStatus backAstern() {
        astern = true;
        const Pose &pose = vehicle.measured();
        return backTo(pose[X] - BACK_OFF * std::cos(pose[YAW]), pose[Y] - BACK_OFF * std::sin(pose[YAW]));
    }

    BT::NodeStatus backTo(const double x, const double y) {
        id = vehicle.moveTo({x, y, clear_z, UNSET, UNSET, vehicle.measured()[YAW]});
        deadline = MissionClock::now() + BACK_OFF_LIMIT;
        return BT::NodeStatus::RUNNING;
    }

    // How far from the move's y, z the tool's x axis meets the frame's x = 0 plane, as the vehicle is now.
    double miss() const {
        const Pose &pose = vehicle.measured();
        tf2::Quaternion attitude;
        attitude.setRPY(pose[ROLL], pose[PITCH], pose[YAW]);
        const tf2::Transform tool = tf2::Transform(attitude, {pose[X], pose[Y], pose[Z]}) * mount;
        const Pose from = into(frame, {tool.getOrigin().x(), tool.getOrigin().y(), tool.getOrigin().z(), 0, 0, 0});
        const tf2::Vector3 axis = tool.getBasis().getColumn(0);
        const Pose along = into({0, 0, 0, 0, 0, frame[YAW]}, {axis.x(), axis.y(), axis.z(), 0, 0, 0});
        if (along[X] < 0.5 || from[X] >= 0.0) {
            return FAR;  // pointing past it, or beyond it
        }
        const double range = -from[X] / along[X];
        const auto off = [&](const std::size_t a) {
            return from[a] + range * along[a] - (std::isfinite(local[a]) ? local[a] : 0.0);
        };
        return std::hypot(off(Y), off(Z));
    }

    bool nearEnough() const {
        return loose_tolerance > 0.0 && way.size() < 2 &&
               (aim ? miss() <= loose_tolerance
                    : vehicle.progress(id, axes, loose_tolerance, M_PI, blind) == Vehicle::Progress::ARRIVED);
    }

    BT::NodeStatus giveUp(const char *why) {
        const bool near = nearEnough();
        RCLCPP_WARN(logger(), "%s: %s %.2f m and %.2f rad off%s%s.", name().c_str(), why, vehicle.distance(axes),
                    vehicle.angle(axes), aim ? std::format(", aiming {:.2f} m off", miss()).c_str() : "",
                    near ? ": near enough" : "");
        if (near) {
            return BT::NodeStatus::SUCCESS;
        }
        vehicle.hold(axes);
        return BT::NodeStatus::FAILURE;
    }

    BT::NodeStatus fail(const std::string &why) {
        RCLCPP_ERROR(logger(), "%s: %s.", name().c_str(), why.c_str());
        vehicle.hold(axes);
        return BT::NodeStatus::FAILURE;
    }

    // As the ports give it, in the frame.
    Pose local = UNSET_POSE;
    double altitude = UNSET;
    double speed = 1.0;
    double tolerance = 0.0;
    double angle_tolerance = 0.0;
    double loose_tolerance = 0.0;
    double max_shift = 0.0;
    bool rests = false;
    bool aim = false;
    bool blind = false;
    bool face = false;
    double heading = 0.0;  // to look along
    bool around = false;
    std::vector<Point> way;  // if around: the corners, and `there`
    double room = NARROW;    // beside it
    MissionClock::time_point planned;
    MissionClock::duration settle{};
    Axes axes{};

    Pose frame{};
    std::string prop;  // whose frame it is, if a prop's
    std::uint32_t prop_id = 0;
    Pose first{};  // the frame when the move began
    bool relative_altitude = false;
    tf2::Transform mount;  // the tool's, in base_link

    Pose there{};   // the tool's target, as last sent
    Pose target{};  // base_link's
    std::uint64_t id = 0;
    MissionClock::time_point deadline;
    MissionClock::time_point checked;
    MissionClock::time_point progressed;
    std::optional<MissionClock::time_point> still_since;
    MissionClock::duration unmeasured{};
    bool backing = false;
    bool astern = false;
    double clear_z = UNSET;  // to back off to
    // To the target as last sent, m and rad, and how much closer it came to this one and those before since
    // `progressed`, when it was at `counted_from`.
    double to_go = FAR, to_turn = FAR;
    double gone = 0.0, turned = 0.0;
    Pose counted_from{};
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
            return refuse("needs a velocity and a duration_msec of 0 or more");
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
    Pose velocity = UNSET_POSE;
    Axes axes{};
    MissionClock::time_point end;
    MissionClock::time_point resend;
};

// Turns through `yaw` at `rate`, counting the measured turn. Within HANDOFF of the end it sets the final heading as a
// target, which sub_control brakes into; stopping the velocity there would overshoot. Whole turns end where they began
// whichever way they go: that is the way that undoes the turns so far. The gyro's scale error, 0.3 % by its data sheet,
// adds up with them: always to the left it was 10 degrees by the end of a run.
class Spin : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {
            BT::InputPort<double>(
                "yaw", 2.0 * M_PI,
                "Radians to turn; positive turns left. Whole turns go whichever way undoes earlier ones"),
            BT::InputPort<double>("rate", 0.5, "rad/s"),
            timeoutPort(0, "FAILURE after this long; 0 scales it with the turn"),
        };
    }

    BT::NodeStatus onStart() override {
        int timeout_msec = 0;
        if (!read("yaw", turn) || !read("rate", rate) || !read("timeout_msec", timeout_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        if (!std::isfinite(turn) || !std::isfinite(rate) || rate == 0.0) {
            return refuse("needs a finite yaw and a finite, non-zero rate");
        }
        if (std::fabs(turn) <= ANGLE_TOLERANCE) {
            return BT::NodeStatus::SUCCESS;
        }
        const double whole = 2.0 * M_PI * std::round(turn / (2.0 * M_PI));
        const bool is_whole = whole != 0.0 && std::fabs(turn - whole) < 0.001 * std::fabs(whole);
        if (is_whole && vehicle.turned() * std::copysign(1.0, turn) > M_PI_4) {
            turn = -turn;
        }
        // Counted from the heading the vehicle was meant to have, so a series of spins doesn't drift.
        final_yaw = vehicle.target(YAW) + turn;
        handoff = std::min(HANDOFF + rate * rate / (2.0 * BRAKING), M_PI_2);
        last_yaw = vehicle.measured()[YAW];
        turned = 0.0;
        furthest = 0.0;
        settling = false;
        // One that slides along what it is up against still turns a little.
        least = std::max(ANGLE_PROGRESS, std::fabs(rate) * std::chrono::duration<double>(STUCK_AFTER).count() / 4.0);
        progressed = resend = MissionClock::now();
        deadline =
            progressed + (timeout_msec > 0 ? std::chrono::milliseconds(timeout_msec) : moveTimeout(0.0, 0.0, turn));
        RCLCPP_INFO(logger(), "%s: %.2f rad at %.2f rad/s", name().c_str(), turn, rate);
        return onRunning();
    }

    BT::NodeStatus onRunning() override {
        const auto now = MissionClock::now();
        const double yaw = vehicle.measured()[YAW];
        turned += std::copysign(1.0, turn) * normalizeAngle(yaw - last_yaw);
        last_yaw = yaw;
        if (turned > furthest + (settling ? ANGLE_PROGRESS : least)) {
            furthest = turned;
            progressed = now;
        }

        if (!settling && turned >= std::fabs(turn) - handoff) {
            settling = true;
            id = vehicle.moveTo({UNSET, UNSET, UNSET, UNSET, UNSET, final_yaw});
        }
        if (settling) {
            const auto progress = vehicle.progress(id, YAW_ONLY);
            if (progress == Vehicle::Progress::ARRIVED) {
                return BT::NodeStatus::SUCCESS;
            }
            if (progress == Vehicle::Progress::REJECTED || progress == Vehicle::Progress::LOST) {
                return fail("lost the final heading (sub_control's log says why)");
            }
        } else if (now >= resend) {
            vehicle.drive({UNSET, UNSET, UNSET, UNSET, UNSET, std::copysign(std::fabs(rate), turn)});
            resend = now + RESEND;
        }
        if (now - progressed > STUCK_AFTER) {
            return fail("stuck");
        }
        return now < deadline ? BT::NodeStatus::RUNNING : fail("timed out");
    }

    void onHalted() override { vehicle.hold(YAW_ONLY); }

   private:
    // The final heading takes over as late as it can and still brake: it is turned to at sub_control's full rate, which
    // is no look around. At most a quarter turn before, so that the short way there is the spin's direction.
    static constexpr double HANDOFF = 0.2;  // rad, at the slowest
    static constexpr double BRAKING = 0.8;  // rad/s^2, a little under sub_control's
    static constexpr Axes YAW_ONLY = {false, false, false, false, false, true};

    BT::NodeStatus fail(const char *why) {
        RCLCPP_WARN(logger(), "%s: %s after %.2f of %.2f rad.", name().c_str(), why, turned, std::fabs(turn));
        vehicle.hold(YAW_ONLY);
        return BT::NodeStatus::FAILURE;
    }

    double turn = 0.0;
    double rate = 0.0;
    double final_yaw = 0.0;
    double handoff = 0.0;  // rad before it
    double last_yaw = 0.0;
    double turned = 0.0;  // in the spin's direction
    double furthest = 0.0;
    double least = 0.0;  // to turn in STUCK_AFTER
    bool settling = false;
    std::uint64_t id = 0;
    MissionClock::time_point deadline;
    MissionClock::time_point progressed;
    MissionClock::time_point resend;
};

// Flies an outward square spiral around where the target is, heading unchanged, to look for something with the down
// camera, and leaves out the corners that something stands in the way to. It only ends by failing, after timeout_msec
// or if there is no way on: a reactive parent stops it once the thing is seen.
class Spiral : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {
            BT::InputPort<double>("spacing", 0.25, "Meters between its turns"),
            BT::InputPort<double>("speed", 1.0, "Fraction of sub_control's speed limits"),
            BT::InputPort<std::string>("over", "",
                                       "What to stay over for a while once sub_vision has seen it: maybe_bin"),
            BT::InputPort<std::string>("tool", "", "Frame of the vehicle to bring there in place of base_link"),
            timeoutPort(45000, "FAILURE after this long"),
        };
    }

    BT::NodeStatus onStart() override {
        int timeout_msec = 0;
        std::string tool;
        if (!read("spacing", spacing) || !read("speed", speed) || !read("over", over) || !read("tool", tool) ||
            !read("timeout_msec", timeout_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        const tf2::Transform *mount = tool.empty() ? nullptr : mission.tool(tool);
        if (!tool.empty() && mount == nullptr) {
            return BT::NodeStatus::FAILURE;
        }
        offset = mount != nullptr ? Point{mount->getOrigin().x(), mount->getOrigin().y()} : Point{};
        candidate = sightings = 0;
        staying = false;
        if (!(spacing > 0.0 && speed > 0.0 && speed <= 1.0)) {
            return refuse("spacing must be above 0 and speed in (0, 1]");
        }
        corner = {vehicle.target(X), vehicle.target(Y), 0.0, 0.0, 0.0, vehicle.target(YAW)};
        side = 0;
        bumps.clear();
        deadline = MissionClock::now() + std::chrono::milliseconds(timeout_msec);
        return next();
    }

    BT::NodeStatus onRunning() override {
        const auto now = MissionClock::now();
        if (const auto there = toStayOver(now)) {
            if (!staying || distance(*there, going) > MOVED) {
                id = vehicle.moveTo({there->x, there->y, UNSET, UNSET, UNSET, UNSET}, false, STAYING_SPEED);
                going = *there;
            }
            staying = true;
            return BT::NodeStatus::RUNNING;
        }
        if (std::exchange(staying, false)) {
            // On from where it was.
            id = vehicle.moveTo({corner[X], corner[Y], UNSET, UNSET, UNSET, UNSET}, false, speed);
            nearest = FAR;
            progressed = now;
        }
        const auto progress = vehicle.progress(id, HORIZONTAL, CORNER);
        if (progress == Vehicle::Progress::REJECTED || progress == Vehicle::Progress::LOST || now >= deadline) {
            return end();
        }
        if (progress == Vehicle::Progress::ARRIVED) {
            return next();
        }
        if (progress == Vehicle::Progress::PENDING || !vehicle.measures(HORIZONTAL)) {
            progressed = now;  // its errors are about something else, or guesses
        } else if (const double left = vehicle.distance(HORIZONTAL); left < nearest - PROGRESS) {
            nearest = left;
            progressed = now;
        }
        if (now - progressed > STUCK_AFTER) {
            RCLCPP_WARN(logger(), "%s: something is in the way.", name().c_str());
            bumps.push_back(whatStopped(vehicle, {corner[X], corner[Y]}));
            return next();
        }
        return BT::NodeStatus::RUNNING;
    }

    void onHalted() override { vehicle.hold(HORIZONTAL); }

   private:
    // Turned at this distance, without stopping.
    static constexpr double CORNER = 0.15;  // m
    // By estimate with networks that find a crate once in 15 to 30 looks, five a second, and once in 10 s one that is
    // not there: staying over what was seen once, for so long, and for so much longer each time that it is seen again,
    // finds a crate within a minute in 7 to 9 of 10 searches; just going on, in 3 to 5.
    static constexpr auto STAY = 6s;
    static constexpr auto STAY_LONGER = 3s;
    static constexpr double STAYING_SPEED = 0.5;
    static constexpr double MOVED = 0.05;  // m

    // Where the vehicle has to be with the tool over what may be there, unless that was not seen again for too long.
    std::optional<Point> toStayOver(const MissionClock::time_point now) {
        const Prop *found = over.empty() ? nullptr : mission.prop(over);
        if (found == nullptr) {
            return std::nullopt;
        }
        if (found->id != candidate || found->times_seen > sightings) {
            candidate = found->id;
            sightings = found->times_seen;
            sighted = now;
        }
        if (now - sighted > STAY + (std::min(sightings, 5U) - 1) * STAY_LONGER) {
            return std::nullopt;
        }
        const Pose at = origin(*found);
        const double c = std::cos(vehicle.target(YAW)), s = std::sin(vehicle.target(YAW));
        return Point{at[X] - c * offset.x + s * offset.y, at[Y] - s * offset.x - c * offset.y};
    }

    // To the next corner that nothing stands in the way to. Forward, left, back, right, each length twice: 1, 1, 2, 2,
    // 3, 3, ...
    BT::NodeStatus next() {
        std::vector<Obstacle> obstacles = mission.obstacles(NARROW, 0.0);
        for (const Point &bump : bumps) {
            obstacles.push_back({bump, 0.0, NARROW});
        }
        const Point from = here(vehicle);
        for (int tried = 0; tried < 4; ++tried) {
            const double length = spacing * (side / 2 + 1) * (side % 4 < 2 ? 1.0 : -1.0);
            corner = side % 2 == 0 ? outOf(corner, {length, 0.0, 0.0, 0.0, 0.0, 0.0})
                                   : outOf(corner, {0.0, length, 0.0, 0.0, 0.0, 0.0});
            ++side;
            const Point to = {corner[X], corner[Y]};
            const bool clear = std::ranges::all_of(obstacles, [&](const Obstacle &one) {
                return distance(one.at, to) > std::min(one.berth, distance(one.at, from));
            });
            if (clear && route(from, to, obstacles).size() == 1) {
                id = vehicle.moveTo({to.x, to.y, UNSET, UNSET, UNSET, UNSET}, false, speed);
                nearest = FAR;
                progressed = MissionClock::now();
                return BT::NodeStatus::RUNNING;
            }
        }
        return end();
    }

    BT::NodeStatus end() {
        vehicle.hold(HORIZONTAL);
        return BT::NodeStatus::FAILURE;
    }

    double spacing = 0.0;
    double speed = 1.0;
    Pose corner{};
    int side = 0;
    std::uint64_t id = 0;
    double nearest = FAR;      // to the corner, m
    std::vector<Point> bumps;  // what was in its way
    MissionClock::time_point progressed;
    MissionClock::time_point deadline;

    std::string over;  // what may be there
    Point offset{};    // of the tool, from base_link
    unsigned candidate = 0, sightings = 0;
    MissionClock::time_point sighted;  // when it was last seen once more
    bool staying = false;
    Point going{};  // to be over it
};

// Rises until the water ends, then keeps pressing up gently so that it is seen to be up. Only here may the vehicle go
// above Vehicle::ceiling: a breach outside the octagon ends the run, so it must be inside, unless told otherwise.
class Surface : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {
            BT::InputPort<bool>("anywhere", false, "Also outside the octagon, which ends the run"),
            BT::InputPort<int>("hold_msec", 5000, "Stay up this long"),
        };
    }

    BT::NodeStatus onStart() override {
        int hold_msec = 0;
        if (!read("anywhere", anywhere) || !read("hold_msec", hold_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        if (!anywhere && fromMiddle() > inside()) {
            return refuse(std::format("not in the octagon, but {:.1f} m from its middle", fromMiddle()));
        }
        hold = std::chrono::milliseconds(hold_msec);
        up.reset();
        highest = vehicle.measured()[Z];
        risen = MissionClock::now();
        vehicle.rise(ABOVE_WATER, SPEED);
        return BT::NodeStatus::RUNNING;
    }

    BT::NodeStatus onRunning() override {
        const auto now = MissionClock::now();
        const double z = vehicle.measured()[Z];
        if (up) {
            return now - *up >= hold ? BT::NodeStatus::SUCCESS : BT::NodeStatus::RUNNING;
        }
        if (!anywhere && fromMiddle() > inside() + DRIFT) {
            RCLCPP_ERROR(logger(), "%s: drifted out of the octagon, diving.", name().c_str());
            vehicle.moveTo({UNSET, UNSET, vehicle.ceiling, UNSET, UNSET, UNSET});
            return BT::NodeStatus::FAILURE;
        }
        if (z > highest + RISE) {
            highest = z;
            risen = now;
        }
        // Whatever the depth sensor calls it, where it stops rising is the surface. Below the ceiling it is not:
        // something is above the vehicle.
        if (z > vehicle.ceiling && now - risen > STOPPED_RISING) {
            up = now;
            vehicle.stayUp();
        } else if (now - risen > STUCK_AFTER) {
            RCLCPP_ERROR(logger(), "%s: held down at z = %.2f.", name().c_str(), z);
            vehicle.hold({false, false, true, false, false, false});
            return BT::NodeStatus::FAILURE;
        }
        return BT::NodeStatus::RUNNING;
    }

    void onHalted() override { vehicle.hold({false, false, true, false, false, false}); }

   private:
    // base_link floats at about -0.3, so this is out of reach even if the depth's zero was taken 0.4 m under water.
    static constexpr double ABOVE_WATER = 0.3;  // m
    static constexpr double SPEED = 0.6;        // of sub_control's limit
    static constexpr double RISE = 0.03;        // m
    static constexpr auto STOPPED_RISING = 2s;
    static constexpr double HULL = 0.69;  // m, from its middle to beyond its corners
    static constexpr double DRIFT = 0.3;  // m

    // How far from the octagon's middle the vehicle's may be with all of the hull inside, m.
    double inside() const { return mission.parameters.measures().at("octagon_radius") - HULL; }

    double fromMiddle() const {
        const Prop *octagon = mission.prop("octagon");
        if (octagon == nullptr) {
            return FAR;
        }
        const Pose at = into(origin(*octagon), vehicle.measured());
        return std::hypot(at[X], at[Y]);
    }

    bool anywhere = false;
    MissionClock::duration hold{};
    double highest = 0.0;
    MissionClock::time_point risen;
    std::optional<MissionClock::time_point> up;
};

// Holds x, y, z and yaw where they come to rest, level.
class Stop : public MissionAction<BT::SyncActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() { return {}; }

    BT::NodeStatus tick() override {
        vehicle.stop();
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
    factory.registerNodeType<Spiral>("Spiral", std::ref(mission));
    factory.registerNodeType<Surface>("Surface", std::ref(mission));
    factory.registerNodeType<Stop>("Stop", std::ref(mission));
    factory.registerNodeType<SavePose>("SavePose", std::ref(mission));
}
