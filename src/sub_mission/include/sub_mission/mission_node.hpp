#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "behaviortree_cpp/bt_factory.h"
#include "behaviortree_cpp/loggers/groot2_publisher.h"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "sub_mission/vehicle.hpp"
#include "sub_vision_interfaces/msg/prop_array.hpp"

class MissionNode : public rclcpp::Node {
   public:
    using Prop = sub_vision_interfaces::msg::Prop;

    MissionNode();

    // Loads the mission, waits for the kill-switch release and sub_control to arm, then runs it. False if the mission
    // could not be loaded.
    bool run();
    bool load_mission();
    void activate();
    void execute();
    // Ends the run between ticks, stopping the vehicle. Async-signal-safe: mission.cpp's signal handler calls it.
    void interrupt() { interrupted = true; }

    // The C++ nodes trees can use.
    void registerNodes(BT::BehaviorTreeFactory &factory);
    // Entries every tree can read: @role.
    void initBlackboard(BT::Blackboard &blackboard) const;

    void kill_callback(const std_msgs::msg::Bool &msg);
    void props_callback(const sub_vision_interfaces::msg::PropArray &msg);

    // sub_vision's track of a prop, if it has one seen at least `min_seen` times.
    const Prop *prop(const std::string &name, unsigned min_seen = 1) const;

    // Name (resources/missions/<name>.xml) or path of the mission to run.
    std::string mission;
    // SURVEY or SEARCH.
    std::string role;
    // Port of the Groot2 live view, which takes the next one too; 0 turns it off.
    unsigned groot_port = 0;

    // Callbacks run on the executor thread and execute() ticks the tree on another, so the state below is only touched
    // under state_mutex, which each tick holds.
    Vehicle vehicle;
    std::map<std::string, Prop> props;
    std::atomic<bool> killed{true};
    std::atomic<bool> armed{false};

   private:
    std::mutex state_mutex;
    // Released-to-killed transitions, so execute() sees a kill shorter than a tick.
    std::uint64_t kill_count = 0;
    std::atomic<bool> interrupted{false};

    rclcpp::SubscriptionBase::SharedPtr kill_sub, armed_sub, error_sub, odometry_sub, props_sub;

    // Null if groot_port is 0 or taken. Before `tree`, so it still sees the halt ~Tree does.
    std::unique_ptr<BT::Groot2Publisher> groot_publisher;
    std::unique_ptr<BT::StatusChangeLogger> status_logger;
    // Last, so it is destroyed first: ~Tree halts running nodes, which use the members above.
    std::optional<BT::Tree> tree;
};
