#include <algorithm>
#include <chrono>
#include <exception>
#include <format>
#include <functional>
#include <string>
#include <vector>

#include "nodes.hpp"
#include "sub_mission/mission_clock.hpp"

namespace {

using TaskMsg = MissionNode::TaskMsg;

double seconds(const MissionClock::duration duration) { return std::chrono::duration<double>(duration).count(); }

// Bounds a part of the mission: in time, in the props the models look for, and in what an error can take down. A task
// is done once in a run, by its name: met again, or after the mission process died, it returns how it ended.
class Task : public MissionAction<BT::DecoratorNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {
            BT::InputPort<double>("budget_sec", 0.0, "FAILURE after this long; 0 is no limit"),
            BT::InputPort<double>("reserve_sec", 0.0,
                                  "Seconds of the run to keep for what comes after: cuts the budget, and skips the "
                                  "task if under a quarter of it is left"),
            BT::InputPort<std::string>("props", "", "Props the models should look for, ; between: bin_*;path_2"),
            BT::InputPort<int>("points", 0, "The most it can score, for the log"),
        };
    }

    BT::NodeStatus tick() override {
        if (status() == BT::NodeStatus::IDLE) {
            const BT::NodeStatus started = start();
            if (started != BT::NodeStatus::RUNNING) {
                return started;
            }
            setStatus(BT::NodeStatus::RUNNING);
        }

        TaskRecord &record = mission.task(name());
        record.duration = seconds(MissionClock::now() - began);
        if ((budget > 0.0 && record.duration > budget) || (reserve > 0.0 && mission.time_left() < reserve)) {
            haltChild();
            return finish(TaskMsg::TIMED_OUT);
        }
        try {
            const BT::NodeStatus result = child_node_->executeTick();
            if (result == BT::NodeStatus::RUNNING) {
                return result;
            }
            resetChild();
            return finish(result == BT::NodeStatus::FAILURE ? TaskMsg::FAILED : TaskMsg::SUCCEEDED);
        } catch (const std::exception &error) {
            // A mistake in one task's tree, such as a script reading an unset entry, must not cost the others.
            RCLCPP_ERROR(logger(), "%s: %s", name().c_str(), error.what());
            haltChild();
            return finish(TaskMsg::FAILED);
        }
    }

    void halt() override {
        const bool running = status() == BT::NodeStatus::RUNNING;
        DecoratorNode::halt();
        if (running) {
            mission.task(name()).state = TaskMsg::PENDING;
            mission.focus(focus_before);
            mission.report();
        }
    }

   private:
    // A task whose innermost work has brought the process down this often is given up.
    static constexpr int MAX_CRASHES = 2;

    BT::NodeStatus start() {
        std::string props;
        int points = 0;
        if (!read("budget_sec", budget) || !read("reserve_sec", reserve) || !read("props", props) ||
            !read("points", points)) {
            return BT::NodeStatus::FAILURE;
        }
        if (name() == registrationName()) {
            return refuse("needs a name, which it is remembered by");
        }
        TaskRecord &record = mission.task(name());
        if (record.crashes >= MAX_CRASHES && record.state == TaskMsg::PENDING) {
            RCLCPP_ERROR(logger(), "%s: brought the mission down %d times, given up.", name().c_str(), record.crashes);
            record.state = TaskMsg::FAILED;
        }
        if (record.state != TaskMsg::PENDING) {
            RCLCPP_INFO(logger(), "Task %s is over already.", name().c_str());
            return record.state == TaskMsg::SUCCEEDED ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
        }
        const double left = mission.time_left() - reserve;
        if (reserve > 0.0 && left < budget / 4.0) {
            RCLCPP_WARN(logger(), "Task %s skipped: %.0f s left, %.0f of them for later.", name().c_str(),
                        mission.time_left(), reserve);
            record.state = TaskMsg::SKIPPED;
            mission.report();
            return BT::NodeStatus::FAILURE;
        }
        RCLCPP_INFO(logger(), "Task %s started: up to %d points, %s, %.0f s of the run left.", name().c_str(), points,
                    budget > 0.0 ? std::format("{:.0f} s for it", budget).c_str() : "no limit", mission.time_left());
        began = MissionClock::now();
        record.state = TaskMsg::RUNNING;
        focus_before = mission.focused;
        std::vector<std::string> wanted;
        for (const auto &prop : BT::splitString(props, ';')) {
            wanted.emplace_back(prop);
        }
        mission.focus(wanted);
        mission.report();
        return BT::NodeStatus::RUNNING;
    }

    BT::NodeStatus finish(const std::uint8_t state) {
        TaskRecord &record = mission.task(name());
        record.state = state;
        const bool succeeded = state == TaskMsg::SUCCEEDED;
        RCLCPP_INFO(logger(), "Task %s %s after %.0f s.", name().c_str(),
                    succeeded                     ? "succeeded"
                    : state == TaskMsg::TIMED_OUT ? "ran out of time"
                                                  : "failed",
                    record.duration);
        mission.focus(focus_before);
        mission.report();
        return succeeded ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
    }

    double budget = 0.0;
    double reserve = 0.0;
    MissionClock::time_point began;
    // An outer task's, to go back to.
    std::vector<std::string> focus_before;
};

// Waits on the mission's clock. BehaviorTree.CPP's own Sleep, Delay and Timeout run on wall time, in simulation too,
// and halt their children from another thread: a test keeps them out of our trees.
class Wait : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() { return {BT::InputPort<int>("msec", "How long")}; }

    BT::NodeStatus onStart() override {
        int msec = 0;
        if (!read("msec", msec)) {
            return BT::NodeStatus::FAILURE;
        }
        end = MissionClock::now() + std::chrono::milliseconds(msec);
        return onRunning();
    }

    BT::NodeStatus onRunning() override {
        return MissionClock::now() < end ? BT::NodeStatus::RUNNING : BT::NodeStatus::SUCCESS;
    }

    void onHalted() override {}

   private:
    MissionClock::time_point end;
};

// Whether something is fitted (parameter capabilities, from the vehicle's description).
class Has : public MissionAction<BT::ConditionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {BT::InputPort<std::string>("device", "torpedoes, droppers, grabber or hydrophones")};
    }

    BT::NodeStatus tick() override {
        std::string device;
        return read("device", device) && std::ranges::count(mission.parameters.capabilities, device) > 0
                   ? BT::NodeStatus::SUCCESS
                   : BT::NodeStatus::FAILURE;
    }
};

}  // namespace

void registerTaskNodes(BT::BehaviorTreeFactory &factory, MissionNode &mission) {
    factory.registerNodeType<Task>("Task", std::ref(mission));
    factory.registerNodeType<Wait>("Wait", std::ref(mission));
    factory.registerNodeType<Has>("Has", std::ref(mission));
}
