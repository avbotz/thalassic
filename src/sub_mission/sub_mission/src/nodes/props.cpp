#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <string>

#include "nodes.hpp"
#include "sub_mission/lane.hpp"
#include "sub_mission/mission_clock.hpp"

namespace sub_mission {

namespace {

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

    bool read_ports() {
        return this->read("prop", pattern_) && this->read("min_seen", min_seen_) && this->read("within", within_) &&
               this->read("ahead", ahead_) && this->read("max_sigma", max_sigma_);
    }

    template <class Accept>
    const Prop* find(const Accept& accept) {
        const Prop* nearest = nullptr;
        double least = within_ > 0.0 ? within_ : std::numeric_limits<double>::infinity();
        for (const std::string& name : this->surroundings_.prop_names()) {
            const Prop* prop = matches(pattern_, name) ? this->surroundings_.prop(name, min_seen_) : nullptr;
            if (prop == nullptr || (max_sigma_ > 0.0 && sigma(*prop) > max_sigma_) || !accept(*prop)) {
                continue;
            }
            const Pose at = into(origin(*prop), this->vehicle_.measured());
            const double distance = std::hypot(at[X], at[Y]);
            if (distance <= least && (!ahead_ || at[X] < 0.0)) {
                least = distance;
                nearest = prop;
            }
        }
        if (nearest != nullptr) {
            this->setOutput("found", nearest->name);
        }
        return nearest;
    }

    std::string pattern_;

   private:
    unsigned min_seen_ = 0;
    double within_ = 0.0;
    bool ahead_ = false;
    double max_sigma_ = 0.0;
};

class PropSeen : public Sighting<BT::ConditionNode> {
   public:
    using Sighting::Sighting;

    static BT::PortsList providedPorts() { return ports(); }

    BT::NodeStatus tick() override {
        return read_ports() && find([](const Prop&) { return true; }) != nullptr ? BT::NodeStatus::SUCCESS
                                                                                 : BT::NodeStatus::FAILURE;
    }
};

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
        if (!read_ports() || !read("fresh", fresh_) || !read("timeout_msec", timeout_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        before_.clear();
        for (const std::string& name : surroundings_.prop_names()) {
            before_[name] = *surroundings_.prop(name);
        }
        deadline_ = MissionClock::now() + std::chrono::milliseconds(timeout_msec);
        return onRunning();
    }

    BT::NodeStatus onRunning() override {
        const Prop* found = find([this](const Prop& prop) { return is_fresh(prop); });
        if (found != nullptr) {
            RCLCPP_INFO(logger(), "%s: found the %s, %.2f m sure.", name().c_str(), found->name.c_str(), sigma(*found));
            return BT::NodeStatus::SUCCESS;
        }
        if (MissionClock::now() >= deadline_) {
            RCLCPP_WARN(logger(), "%s: no %s found.", name().c_str(), pattern_.c_str());
            return BT::NodeStatus::FAILURE;
        }
        return BT::NodeStatus::RUNNING;
    }

    void onHalted() override {}

   private:
    bool is_fresh(const Prop& prop) {
        Prop& old = before_[prop.name];
        const bool is_another_track = old.id != prop.id;
        if (is_another_track) {
            old = prop;
            old.times_seen = 0;
        }
        // A crate goes by its neighbor's sightings until it has some of its own: then the count falls.
        old.times_seen = std::min(old.times_seen, prop.times_seen);
        return prop.times_seen >= old.times_seen + fresh_;
    }

    unsigned fresh_ = 0;
    std::map<std::string, Prop> before_;
    MissionClock::time_point deadline_;
};

class ReadLabel : public MissionAction<BT::SyncActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {BT::InputPort<std::string>("prop", "Prop name, as sub_vision publishes it"),
                BT::InputPort<std::string>("label", "What to read, e.g. left_panel"),
                BT::OutputPort<std::string>("value", "What it says")};
    }

    BT::NodeStatus tick() override {
        std::string prop, key;
        if (!read("prop", prop) || !read("label", key)) {
            return BT::NodeStatus::FAILURE;
        }
        const Prop* seen = surroundings_.prop(prop);
        const std::string value = seen != nullptr ? label(*seen, key) : "";
        if (value.empty()) {
            return BT::NodeStatus::FAILURE;
        }
        RCLCPP_INFO(logger(), "%s: the %s's %s is %s.", name().c_str(), prop.c_str(), key.c_str(), value.c_str());
        setOutput("value", value);
        return BT::NodeStatus::SUCCESS;
    }
};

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
        const Prop* prop = surroundings_.prop(wanted);
        const Prop* frame = surroundings_.prop(where);
        if (frame == nullptr || (prop == nullptr && wanted != "vehicle")) {
            return BT::NodeStatus::FAILURE;
        }
        const Pose at = into(origin(*frame), prop != nullptr ? origin(*prop) : vehicle_.measured());
        setOutput("x", at[X]);
        setOutput("y", at[Y]);
        return BT::NodeStatus::SUCCESS;
    }
};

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
        const Prop* gate = surroundings_.prop("gate");
        if (gate == nullptr) {
            return BT::NodeStatus::FAILURE;
        }
        const LaneGuess guess = guess_lane(*gate, surroundings_, mission_.measure("gate_lane"));
        log(guess);
        setOutput("through", guess.through);
        setOutput("left", guess.left);
        setOutput("x", guess.next.x);
        setOutput("y", guess.next.y);
        return BT::NodeStatus::SUCCESS;
    }

   private:
    void log(const LaneGuess& guess) const {
        std::string went;
        for (const double pass : guess.passes) {
            went += std::format("{}{:.2f}", went.empty() ? "" : ", ", pass);
        }
        RCLCPP_INFO(logger(),
                    "%s: through it by %.0f %%, and then the left one by %.0f %% (went %s m left of its middle, "
                    "which is %.2f m sure, and %.2f m through it; bumps: %zu); else try %.2f, %.2f.",
                    name().c_str(), 100.0 * guess.through, 100.0 * guess.left, went.empty() ? "nowhere" : went.c_str(),
                    guess.across, guess.along, guess.bumps, guess.next.x, guess.next.y);
    }
};

}

void register_prop_nodes(BT::BehaviorTreeFactory& factory, Mission& mission) {
    factory.registerNodeType<PropSeen>("PropSeen", std::ref(mission));
    factory.registerNodeType<WaitForProp>("WaitForProp", std::ref(mission));
    factory.registerNodeType<ReadLabel>("ReadLabel", std::ref(mission));
    factory.registerNodeType<Locate>("Locate", std::ref(mission));
    factory.registerNodeType<LaneTaken>("LaneTaken", std::ref(mission));
}

}
