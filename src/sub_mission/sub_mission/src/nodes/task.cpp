#include <chrono>
#include <exception>
#include <format>
#include <functional>
#include <string>
#include <vector>

#include "nodes.hpp"
#include "sub_mission/mission_clock.hpp"
#include "sub_mission_interfaces/msg/task_status.hpp"

namespace sub_mission {

namespace {

using sub_mission_interfaces::msg::TaskStatus;

constexpr int MAX_CRASHES = 2;
constexpr double LEAST_SHARE = 0.25;

const char* outcome(const std::uint8_t state) {
    switch (state) {
        case TaskStatus::SUCCEEDED:
            return "succeeded";
        case TaskStatus::TIMED_OUT:
            return "ran out of time";
        default:
            return "failed";
    }
}

// Done once in a run, by its name: after that, or after a crash, it returns how it ended.
class Task : public MissionAction<BT::DecoratorNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {
            BT::InputPort<double>("budget_sec", 0.0, "FAILURE after this long; 0 is no limit"),
            BT::InputPort<double>("reserve_sec", 0.0,
                                  "Seconds of the run to keep for what comes after: cuts the budget, and skips the "
                                  "task if under a quarter of it is left"),
            BT::InputPort<std::vector<std::string>>("props", "",
                                                    "Props the models should look for, ; between: bin_*;path_2"),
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

        const double duration = record().duration = to_seconds(MissionClock::now() - began_);
        if ((budget_ > 0.0 && duration > budget_) || (reserve_ > 0.0 && mission_.time_left() < reserve_)) {
            haltChild();
            return finish(TaskStatus::TIMED_OUT);
        }
        try {
            const BT::NodeStatus result = child_node_->executeTick();
            if (result == BT::NodeStatus::RUNNING) {
                return result;
            }
            resetChild();
            return finish(result == BT::NodeStatus::FAILURE ? TaskStatus::FAILED : TaskStatus::SUCCEEDED);
        } catch (const std::exception& error) {
            // A mistake in one task's tree, such as an unset entry, must not cost the others.
            RCLCPP_ERROR(logger(), "%s: %s", name().c_str(), error.what());
            haltChild();
            return finish(TaskStatus::FAILED);
        }
    }

    void halt() override {
        const bool running = status() == BT::NodeStatus::RUNNING;
        DecoratorNode::halt();
        if (running) {
            record().state = TaskStatus::PENDING;
            mission_.focus(focus_before_);
            mission_.report();
        }
    }

   private:
    TaskRecord& record() { return mission_.tasks.at(name()); }

    BT::NodeStatus start() {
        std::vector<std::string> props;
        if (!read("budget_sec", budget_) || !read("reserve_sec", reserve_) || !read("props", props)) {
            return BT::NodeStatus::FAILURE;
        }
        if (name() == registrationName()) {
            return refuse("needs a name, which it is remembered by");
        }
        TaskRecord& record = this->record();
        if (record.crashes >= MAX_CRASHES && record.state == TaskStatus::PENDING) {
            RCLCPP_ERROR(logger(), "%s: brought the mission down %d times, given up.", name().c_str(), record.crashes);
            record.state = TaskStatus::FAILED;
        }
        if (record.state != TaskStatus::PENDING) {
            RCLCPP_INFO(logger(), "Task %s is over already.", name().c_str());
            return record.state == TaskStatus::SUCCEEDED ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
        }
        if (reserve_ > 0.0 && mission_.time_left() - reserve_ < LEAST_SHARE * budget_) {
            RCLCPP_WARN(logger(), "Task %s skipped: %.0f s left, %.0f of them for later.", name().c_str(),
                        mission_.time_left(), reserve_);
            record.state = TaskStatus::SKIPPED;
            mission_.report();
            return BT::NodeStatus::FAILURE;
        }
        RCLCPP_INFO(logger(), "Task %s started: %s, %.0f s of the run left.", name().c_str(),
                    budget_ > 0.0 ? std::format("{:.0f} s for it", budget_).c_str() : "no limit", mission_.time_left());
        began_ = MissionClock::now();
        record.state = TaskStatus::RUNNING;
        focus_before_ = mission_.focused();
        mission_.focus(props);
        mission_.report();
        return BT::NodeStatus::RUNNING;
    }

    BT::NodeStatus finish(const std::uint8_t state) {
        record().state = state;
        RCLCPP_INFO(logger(), "Task %s %s after %.0f s.", name().c_str(), outcome(state), record().duration);
        mission_.focus(focus_before_);
        mission_.report();
        return state == TaskStatus::SUCCEEDED ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
    }

    double budget_ = 0.0;   // [s]
    double reserve_ = 0.0;  // [s]
    MissionClock::time_point began_;
    std::vector<std::string> focus_before_;
};

// BehaviorTree.CPP's Sleep, Delay and Timeout run on wall time and halt their children from another thread.
class Wait : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() { return {BT::InputPort<int>("msec", "How long")}; }

    BT::NodeStatus onStart() override {
        int msec = 0;
        if (!read("msec", msec)) {
            return BT::NodeStatus::FAILURE;
        }
        end_ = MissionClock::now() + std::chrono::milliseconds(msec);
        return onRunning();
    }

    BT::NodeStatus onRunning() override {
        return MissionClock::now() < end_ ? BT::NodeStatus::RUNNING : BT::NodeStatus::SUCCESS;
    }

    void onHalted() override {}

   private:
    MissionClock::time_point end_;
};

}

void register_task_nodes(BT::BehaviorTreeFactory& factory, Mission& mission) {
    factory.registerNodeType<Task>("Task", std::ref(mission));
    factory.registerNodeType<Wait>("Wait", std::ref(mission));
}

}
