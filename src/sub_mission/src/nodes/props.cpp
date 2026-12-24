#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "nodes.hpp"
#include "sub_mission/mission_clock.hpp"

namespace {

// The ports of a node that asks for a sighting, and the nearest prop that answers them.
template <class Base>
class Sighting : public MissionAction<Base> {
   public:
    using MissionAction<Base>::MissionAction;

   protected:
    static BT::PortsList ports() {
        return {
            BT::InputPort<std::string>("prop", "Prop name, or a prefix ending in * for any of them: bin_*"),
            BT::InputPort<unsigned>("min_seen", 5, "Sightings that count as found; 0 takes the course map's word"),
            BT::InputPort<double>("within", 0.0, "Meters from the vehicle, not to take the next course's; 0 is any"),
            BT::InputPort<bool>("ahead", false, "Only one the vehicle has yet to pass, along the prop's own x"),
            BT::InputPort<double>("max_sigma", 0.0, "Meters its place may be uncertain by (1 sigma); 0 is any"),
            BT::OutputPort<std::string>("found", "Name of the nearest that fits"),
        };
    }

    bool readPorts() {
        return this->read("prop", pattern) && this->read("min_seen", min_seen) && this->read("within", within) &&
               this->read("ahead", ahead) && this->read("max_sigma", max_sigma);
    }

    // `accept` says what else it has to be.
    template <class Accept>
    const Prop *find(const Accept &accept) {
        const Prop *nearest = nullptr;
        double least = within > 0.0 ? within : std::numeric_limits<double>::infinity();
        for (const std::string &name : this->mission.prop_names()) {
            const Prop *prop = matches(pattern, name) ? this->mission.prop(name, min_seen) : nullptr;
            if (prop == nullptr || (max_sigma > 0.0 && sigma(*prop) > max_sigma) || !accept(*prop)) {
                continue;
            }
            const Pose at = into(origin(*prop), this->vehicle.measured());
            const double distance = std::hypot(at[X], at[Y]);
            if (distance <= least && (!ahead || at[X] < 0.0)) {
                least = distance;
                nearest = prop;
            }
        }
        if (nearest != nullptr) {
            this->setOutput("found", nearest->name);
        }
        return nearest;
    }

    std::string pattern;
    unsigned min_seen = 0;
    double within = 0.0;
    bool ahead = false;
    double max_sigma = 0.0;
};

// Whether a prop is known, for reactive searches and for choosing what to do.
class PropSeen : public Sighting<BT::ConditionNode> {
   public:
    using Sighting::Sighting;

    static BT::PortsList providedPorts() { return ports(); }

    BT::NodeStatus tick() override {
        return readPorts() && find([](const Prop &) { return true; }) != nullptr ? BT::NodeStatus::SUCCESS
                                                                                 : BT::NodeStatus::FAILURE;
    }
};

// Waits until a prop has been seen min_seen times, `fresh` of them since the wait began.
class WaitForProp : public Sighting<BT::StatefulActionNode> {
   public:
    using Sighting::Sighting;

    static BT::PortsList providedPorts() {
        BT::PortsList list = ports();
        list.insert(BT::InputPort<unsigned>("fresh", 0, "Sightings to wait for from now on, e.g. from a better place"));
        list.insert(BT::InputPort<int>("timeout_msec", 5000, "FAILURE after this long"));
        return list;
    }

    BT::NodeStatus onStart() override {
        int timeout_msec = 0;
        if (!readPorts() || !read("fresh", fresh) || !read("timeout_msec", timeout_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        before.clear();
        for (const std::string &name : mission.prop_names()) {
            if (const Prop *prop = mission.prop(name)) {
                before[name] = *prop;
            }
        }
        deadline = MissionClock::now() + std::chrono::milliseconds(timeout_msec);
        return onRunning();
    }

    BT::NodeStatus onRunning() override {
        const Prop *found = find([this](const Prop &prop) {
            Prop &old = before[prop.name];
            if (old.id != prop.id) {  // another track, which is all new
                old = prop;
                old.times_seen = 0;
            }
            // A crate goes by its neighbor's sightings until it has some of its own: then the count falls.
            old.times_seen = std::min(old.times_seen, prop.times_seen);
            return prop.times_seen >= old.times_seen + fresh;
        });
        if (found != nullptr) {
            RCLCPP_INFO(logger(), "%s: found the %s, %.2f m sure.", name().c_str(), found->name.c_str(), sigma(*found));
            return BT::NodeStatus::SUCCESS;
        }
        if (MissionClock::now() >= deadline) {
            RCLCPP_WARN(logger(), "%s: no %s found.", name().c_str(), pattern.c_str());
            return BT::NodeStatus::FAILURE;
        }
        return BT::NodeStatus::RUNNING;
    }

    void onHalted() override {}

   private:
    unsigned fresh = 0;
    std::map<std::string, Prop> before;
    MissionClock::time_point deadline;
};

// Waits for sub_vision to read something off a prop, e.g. the gate's left_panel.
class ReadLabel : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {BT::InputPort<std::string>("prop", "Prop name, as sub_vision publishes it"),
                BT::InputPort<std::string>("label", "What to read, e.g. left_panel"),
                BT::OutputPort<std::string>("value", "What it says"),
                BT::InputPort<int>("timeout_msec", 0, "FAILURE after this long")};
    }

    BT::NodeStatus onStart() override {
        int timeout_msec = 0;
        if (!read("prop", prop) || !read("label", key) || !read("timeout_msec", timeout_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        deadline = MissionClock::now() + std::chrono::milliseconds(timeout_msec);
        return onRunning();
    }

    BT::NodeStatus onRunning() override {
        const Prop *seen = mission.prop(prop);
        if (const std::string value = seen != nullptr ? label(*seen, key) : ""; !value.empty()) {
            RCLCPP_INFO(logger(), "%s: the %s's %s is %s.", name().c_str(), prop.c_str(), key.c_str(), value.c_str());
            setOutput("value", value);
            return BT::NodeStatus::SUCCESS;
        }
        return MissionClock::now() < deadline ? BT::NodeStatus::RUNNING : BT::NodeStatus::FAILURE;
    }

    void onHalted() override {}

   private:
    std::string prop;
    std::string key;
    MissionClock::time_point deadline;
};

// Gives the lane under the role's pictures: as sub_vision reads a panel of the gate, else as the crew said (left_role),
// or as the course map has it, else the left one, as either scores.
class ChooseGateLane : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {BT::OutputPort<double>("y", "The lane's y in the gate's frame (left positive)"),
                BT::OutputPort<double>("side", "+1 for the left lane, -1 for the right"),
                BT::InputPort<std::string>("role", "{@role}", "SURVEY or SEARCH"),
                BT::InputPort<int>("timeout_msec", 8000, "How long a panel may take to be read")};
    }

    BT::NodeStatus onStart() override {
        int timeout_msec = 0;
        if (!read("role", role) || !read("timeout_msec", timeout_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        deadline = MissionClock::now() + std::chrono::milliseconds(timeout_msec);
        return onRunning();
    }

    BT::NodeStatus onRunning() override {
        if (const Prop *gate = mission.prop("gate")) {
            for (const auto &label : gate->labels) {
                const bool left = label.key == "left_panel";
                if ((left || label.key == "right_panel") && (label.value == "SURVEY" || label.value == "SEARCH")) {
                    // One panel is enough: the other role's is on the other side.
                    return choose((label.value == role) == left, "as read off the gate");
                }
            }
        }
        if (MissionClock::now() < deadline) {
            return BT::NodeStatus::RUNNING;
        }
        const std::string told = mission.leftRole();
        return told.empty() ? choose(true, "by guess: the gate's panels were not read")
                            : choose(told == role, mission.parameters.left_role.empty()
                                                       ? "as the course map has it: the gate's panels were not read"
                                                       : "as the crew said: the gate's panels were not read");
    }

    void onHalted() override {}

   private:
    BT::NodeStatus choose(const bool left, const char *why) {
        const double side = left ? 1.0 : -1.0;
        setOutput("y", side * mission.parameters.measures().at("gate_lane"));
        setOutput("side", side);
        RCLCPP_INFO(logger(), "%s: %s is on the %s, %s.", name().c_str(), role.c_str(), left ? "left" : "right", why);
        return BT::NodeStatus::SUCCESS;
    }

    std::string role;
    MissionClock::time_point deadline;
};

// Where a prop, or the vehicle, is in a frame: for a tree to choose a side by.
class Locate : public MissionAction<BT::SyncActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {BT::InputPort<std::string>("prop", "vehicle", "vehicle, start, or a prop's name"),
                BT::InputPort<std::string>("frame", "A prop's name"),
                BT::OutputPort<double>("x", "Meters along the frame"), BT::OutputPort<double>("y", "Meters left")};
    }

    BT::NodeStatus tick() override {
        std::string wanted, where;
        if (!read("prop", wanted) || !read("frame", where)) {
            return BT::NodeStatus::FAILURE;
        }
        const Prop *prop = mission.prop(wanted);
        const Prop *frame = mission.prop(where);
        if (frame == nullptr || (prop == nullptr && wanted != "vehicle" && wanted != "start")) {
            return BT::NodeStatus::FAILURE;
        }
        const Pose at = into(origin(*frame), prop != nullptr     ? origin(*prop)
                                             : wanted == "start" ? Pose{}
                                                                 : vehicle.measured());
        setOutput("x", at[X]);
        setOutput("y", at[Y]);
        return BT::NodeStatus::SUCCESS;
    }
};

// By the way that the vehicle came: whether it has been through the gate, by which of its lanes, and where to try next.
// When it passed nobody may have seen the gate, and it may have tried several ways: the first that led through counts,
// wherever the gate may be by its covariance and by what the vehicle ran into. That was a leg of it, most likely, or
// another pole, which the map has as far off as the gate until it has been seen.
class LaneTaken : public MissionAction<BT::SyncActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {BT::OutputPort<double>("through", "How likely it has been through the gate: 0 to 1"),
                BT::OutputPort<double>("left", "How likely that was by the left lane, if it was"),
                BT::OutputPort<double>("x", "Meters further on that the gate most likely stands, if it was not"),
                BT::OutputPort<double>("y", "Meters further to the left")};
    }

    BT::NodeStatus tick() override {
        const Prop *gate = mission.prop("gate");
        if (gate == nullptr) {
            return BT::NodeStatus::FAILURE;
        }
        const Pose at = origin(*gate);
        const auto fromIt = [&](const Point &point) -> Point {
            const Pose there = into(at, {point.x, point.y, 0.0, 0.0, 0.0, 0.0});
            return {there[X], there[Y]};
        };
        std::vector<Point> way;
        std::ranges::transform(mission.way, std::back_inserter(way), fromIt);
        const std::vector<Pole> poles = polesFrom(at);
        std::vector<Point> course = {fromIt({0.0, 0.0})};  // what is known of it, and the start
        std::ranges::transform(poles, std::back_inserter(course), &Pole::at);
        for (const std::string &name : mission.prop_names()) {
            const Pose there = origin(*mission.prop(name));
            course.push_back(fromIt({there[X], there[Y]}));
        }
        std::vector<Bump> bumps;
        for (const Point &bump : mission.bumps) {
            // Once for each place, however often it tried that.
            const Point there = fromIt(bump);
            if (!way.empty() &&
                std::ranges::all_of(bumps, [&](const Bump &other) { return distance(there, other.at) > NEAR; })) {
                const Point from =
                    *std::ranges::min_element(way, {}, [&](const Point &p) { return distance(p, there); });
                bumps.push_back({there, from, outside(course, there)});
            }
        }
        // Its covariance, through it and to its left. `besides`: to the side, once it is known how far on it is.
        const auto &odom = gate->pose.covariance;  // of x, y, z, roll, pitch, yaw, by rows
        const double cosine = std::cos(at[YAW]), sine = std::sin(at[YAW]);
        const double xx = cosine * cosine * odom[0] + 2.0 * cosine * sine * odom[1] + sine * sine * odom[7] + EXACT;
        const double yy = sine * sine * odom[0] - 2.0 * cosine * sine * odom[1] + cosine * cosine * odom[7] + EXACT;
        const double xy = cosine * sine * (odom[7] - odom[0]) + (cosine * cosine - sine * sine) * odom[1];
        const double besides = std::sqrt(std::max(yy - xy * xy / xx, EXACT));

        const double leg = 2.0 * mission.parameters.measures().at("gate_lane");
        double all = 0.0, left = 0.0, right = 0.0;
        std::vector<std::pair<Point, double>> elsewhere;  // where it may stand if no pass led through, by how likely
        for (double i = -2.95; i < 3.0; i += 0.1) {       // sigmas
            const double further = i * std::sqrt(xx);
            const std::vector<double> passed = passes(way, further);
            for (double j = -2.95; j < 3.0; j += 0.1) {
                const double aside = xy / xx * further + j * besides;
                double weight = std::exp(-(i * i + j * j) / 2.0);
                for (const Bump &bump : bumps) {
                    weight *= ranInto(bump, poles, {further, aside}, leg);
                }
                all += weight;
                const auto first =
                    std::ranges::find_if(passed, [&](const double pass) { return std::fabs(pass - aside) < leg; });
                if (first != passed.end()) {
                    (*first > aside ? left : right) += weight;
                } else {
                    elsewhere.push_back({{further, aside}, weight});
                }
            }
        }
        const double through = (left + right) / all;
        const double chance = through > 0.0 ? left / (left + right) : 0.5;
        const Point next = whereMost(elsewhere, bumps, leg);
        std::string went;
        for (const double pass : passes(way, 0.0)) {
            went += std::format("{}{:.2f}", went.empty() ? "" : ", ", pass);
        }
        RCLCPP_INFO(logger(),
                    "%s: through it by %.0f %%, and then the left one by %.0f %% (went %s m left of its middle, "
                    "which is %.2f m sure, and %.2f m through it; bumps: %zu); else try %.2f, %.2f.",
                    name().c_str(), 100.0 * through, 100.0 * chance, went.empty() ? "nowhere" : went.c_str(),
                    std::sqrt(yy), std::sqrt(xx), bumps.size(), next.x, next.y);
        setOutput("through", through);
        setOutput("left", chance);
        setOutput("x", next.x);
        setOutput("y", next.y);
        return BT::NodeStatus::SUCCESS;
    }

   private:
    struct Bump {
        Point at, from;  // what stopped the vehicle, and where the vehicle was
        bool wall;       // it may have been the pool's
    };

    struct Pole {
        Point at;      // from the gate
        double sigma;  // m, of a bump to it
        bool shifts;   // it is off as the gate is
    };

    std::vector<Pole> polesFrom(const Pose &gate) const {
        constexpr double MAPPED = 0.4;  // m, one sigma: of the map in the places of two props to each other
        std::vector<Pole> poles;
        for (const Solid &solid : mission.parameters.solids()) {
            for (const std::string &name : mission.prop_names()) {
                const Prop *known = matches(solid.prop, name) ? mission.prop(name) : nullptr;
                // Whoever has not seen the gate goes under its divider: in 1240 simulated flights that stopped 10, the
                // legs 378.
                const bool divider = name == "gate" && solid.left == 0.0;
                if (known != nullptr && !divider) {
                    const Pose at = into(gate, outOf(origin(*known), {0.0, solid.left, 0.0, 0.0, 0.0, 0.0}));
                    const bool seen = known->id != 0;
                    const double own = name == "gate" ? 0.0 : seen ? sigma(*known) : MAPPED;
                    poles.push_back({{at[X], at[Y]}, std::hypot(NEAR, own), name == "gate" || !seen});
                }
            }
        }
        return poles;
    }

    // Whether that is well outside of all of the `course`: further out, one way, than any of it.
    static bool outside(const std::vector<Point> &course, const Point &there) {
        constexpr double WELL = 1.0;  // m
        for (double way = 0.0; way < 2.0 * M_PI; way += 0.2) {
            const auto out = [&](const Point &point) { return point.x * std::cos(way) + point.y * std::sin(way); };
            if (std::ranges::all_of(course, [&](const Point &point) { return out(point) < out(there) - WELL; })) {
                return true;
            }
        }
        return false;
    }

    // How likely the vehicle got stuck there, if the gate stands `off` where it should be, its legs `leg` to either
    // side: at one of the `poles`, or at the pool's wall, and then all of the gate is on this side of that.
    static double ranInto(const Bump &bump, const std::vector<Pole> &poles, const Point &off, const double leg) {
        constexpr double ANYTHING = 0.1;  // of a bump into a pole, right where that is
        const double length = std::max(distance(bump.from, bump.at), 0.01);
        const Point towards{(bump.at.x - bump.from.x) / length, (bump.at.y - bump.from.y) / length};
        const double beyond = (off.x - bump.at.x) * towards.x + (off.y - bump.at.y) * towards.y;
        double likely = ANYTHING + (bump.wall && beyond < -leg * std::fabs(towards.y) ? 1.0 : 0.0);
        for (const Pole &pole : poles) {
            const Point at = pole.shifts ? Point{pole.at.x + off.x, pole.at.y + off.y} : pole.at;
            const double sigmas = distance(bump.at, at) / pole.sigma;
            likely += std::pow(NEAR / pole.sigma, 2) * std::exp(-sigmas * sigmas / 2.0);
        }
        return likely;
    }

    // How far left of its middle the `way` led past `x` in the gate's direction, first to last.
    static std::vector<double> passes(const std::vector<Point> &way, const double x) {
        std::vector<double> passes;
        for (std::size_t i = 1; i < way.size(); ++i) {
            const Point &from = way[i - 1], &to = way[i];
            if (from.x < x && to.x >= x) {
                passes.push_back(from.y + (x - from.x) / (to.x - from.x) * (to.y - from.y));
            }
        }
        return passes;
    }

    // The middle of what one more pass would lead through most of, `leg` being how far the gate's legs are from there.
    // But not where it would run into the same thing again, nor so far off that the next course may begin there. If
    // nothing else is left, where the gate should be.
    static Point whereMost(const std::vector<std::pair<Point, double>> &places, const std::vector<Bump> &bumps,
                           const double leg) {
        constexpr double HULL = 0.3;   // m to either side
        constexpr double ALONG = 1.5;  // m: as far as a pass goes on either side of the gate
        // m: from the farthest start of 2026 a bearing 10 degrees off makes 3.8, and the next gate was 11 from ours.
        constexpr double OURS = 4.5;
        Point best{};
        double most = 0.0;
        for (std::size_t i = 0; i < places.size(); i += 7) {
            const Point &aim = places[i].first;
            double sum = 0.0;
            Point middle{};
            for (const auto &[at, weight] : places) {
                if (std::fabs(at.x - aim.x) < ALONG && std::fabs(at.y - aim.y) < leg - HULL) {
                    sum += weight;
                    middle = {middle.x + weight * at.x, middle.y + weight * at.y};
                }
            }
            if (sum <= most) {
                continue;
            }
            middle = {middle.x / sum, middle.y / sum};
            if (std::hypot(middle.x, middle.y) < OURS && std::ranges::none_of(bumps, [&](const Bump &bump) {
                    return std::fabs(bump.at.x - middle.x) < ALONG + HULL &&
                           std::fabs(bump.at.y - middle.y) < HULL + NEAR;
                })) {
                most = sum;
                best = middle;
            }
        }
        return best;
    }

    // As exact as it can be known by now where the vehicle passed, m².
    static constexpr double EXACT = 0.05 * 0.05;
    // From the hull's end to what stopped it, one sigma, m.
    static constexpr double NEAR = 0.4;
};

// Which of several props another one is by: what the pinger marks. What it says of that itself, its label `at`, comes
// first: its bearings tell the tasks apart long before its place is known. Without it, only one that is next to it.
class NearestProp : public MissionAction<BT::SyncActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {BT::InputPort<std::string>("to", "Prop name"),
                BT::InputPort<std::string>("among", "Prop names, ; between them"),
                BT::OutputPort<std::string>("prop", "The one it is by")};
    }

    BT::NodeStatus tick() override {
        std::string to, among;
        if (!read("to", to) || !read("among", among)) {
            return BT::NodeStatus::FAILURE;
        }
        std::string by;
        if (const Prop *marker = mission.prop(to, 1)) {  // heard, not only on a map
            double least = BESIDE;
            for (const auto &part : BT::splitString(among, ';')) {
                const std::string candidate(part);
                double away = least;
                if (candidate == label(*marker, "at")) {
                    away = 0.0;
                } else if (const Prop *prop = mission.prop(candidate)) {
                    const Pose off = into(origin(*prop), origin(*marker));
                    away = std::hypot(off[X], off[Y]);
                }
                if (away < least) {
                    least = away;
                    by = candidate;
                }
            }
        }
        if (by.empty()) {
            RCLCPP_WARN(logger(), "%s: no telling what the %s is by.", name().c_str(), to.c_str());
            return BT::NodeStatus::FAILURE;
        }
        RCLCPP_INFO(logger(), "%s: the %s is by the %s.", name().c_str(), to.c_str(), by.c_str());
        setOutput("prop", by);
        return BT::NodeStatus::SUCCESS;
    }

   private:
    static constexpr double BESIDE = 3.0;  // m
};

}  // namespace

void registerPropNodes(BT::BehaviorTreeFactory &factory, MissionNode &mission) {
    factory.registerNodeType<PropSeen>("PropSeen", std::ref(mission));
    factory.registerNodeType<WaitForProp>("WaitForProp", std::ref(mission));
    factory.registerNodeType<ReadLabel>("ReadLabel", std::ref(mission));
    factory.registerNodeType<ChooseGateLane>("ChooseGateLane", std::ref(mission));
    factory.registerNodeType<Locate>("Locate", std::ref(mission));
    factory.registerNodeType<LaneTaken>("LaneTaken", std::ref(mission));
    factory.registerNodeType<NearestProp>("NearestProp", std::ref(mission));
}
