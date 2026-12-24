#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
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
        return {BT::InputPort<std::string>("prop", "vehicle", "vehicle, or a prop's name"),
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
        if (frame == nullptr || (prop == nullptr && wanted != "vehicle")) {
            return BT::NodeStatus::FAILURE;
        }
        const Pose at = into(origin(*frame), prop != nullptr ? origin(*prop) : vehicle.measured());
        setOutput("x", at[X]);
        setOutput("y", at[Y]);
        return BT::NodeStatus::SUCCESS;
    }
};

// Which of the gate's lanes the vehicle took, by the way it came and by where the gate is known to be now. When it
// passed nobody may have seen it, and it may have tried several ways: the first that led through counts, wherever
// within its sigma the gate is. FAILURE if hardly any place of it has one.
class LaneTaken : public MissionAction<BT::SyncActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {BT::OutputPort<double>("left", "How likely it was the left one, 0 to 1")};
    }

    BT::NodeStatus tick() override {
        const Prop *gate = mission.prop("gate");
        if (gate == nullptr) {
            return BT::NodeStatus::FAILURE;
        }
        std::vector<double> passes;  // m left of its middle, first to last
        std::optional<Pose> before;
        for (const auto &[x, y] : mission.way) {
            const Pose at = into(origin(*gate), {x, y, 0.0, 0.0, 0.0, 0.0});
            if (before && (*before)[X] < 0.0 && at[X] >= 0.0) {
                const double part = -(*before)[X] / (at[X] - (*before)[X]);
                passes.push_back((*before)[Y] + part * (at[Y] - (*before)[Y]));
            }
            before = at;
        }
        const double leg = 2.0 * mission.parameters.measures().at("gate_lane");
        const double unsure = std::max(sigma(*gate), 0.05);
        double all = 0.0, left = 0.0, right = 0.0;
        for (double off = -4.0; off <= 4.0; off += 0.05) {  // sigmas
            const double weight = std::exp(-off * off / 2.0);
            all += weight;
            const auto first =
                std::ranges::find_if(passes, [&](const double pass) { return std::fabs(pass + off * unsure) < leg; });
            if (first != passes.end()) {
                (*first + off * unsure > 0.0 ? left : right) += weight;
            }
        }
        if (left + right < BARELY * all) {
            RCLCPP_WARN(logger(), "%s: not through the gate, by where it is now.", name().c_str());
            return BT::NodeStatus::FAILURE;
        }
        const double chance = left / (left + right);
        std::string where;
        for (const double pass : passes) {
            where += std::format("{}{:.2f}", where.empty() ? "" : ", ", pass);
        }
        RCLCPP_INFO(logger(), "%s: the left one by %.0f %% (went %s m left of its middle, which is %.2f m sure).",
                    name().c_str(), 100.0 * chance, where.c_str(), unsure);
        setOutput("left", chance);
        return BT::NodeStatus::SUCCESS;
    }

   private:
    static constexpr double BARELY = 0.1;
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
