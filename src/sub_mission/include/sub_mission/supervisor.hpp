#pragma once

#include <sys/types.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "sub_control_interfaces/msg/pose_reset.hpp"
#include "sub_mission/checkpoint.hpp"
#include "sub_mission/parameters.hpp"
#include "sub_mission_interfaces/msg/mission_status.hpp"

// Runs `mission` from the top in a child process at every release sub_control calls a new run, until it is killed, with
// the parameters as they are then: before that, mission/status has what they are. If the process dies during the run,
// the next one carries on from its checkpoint, with the parameters it had.
class Supervisor : public rclcpp::Node {
   public:
    static constexpr int MAX_RELAUNCHES = 3;

    // Runs `executable`, and keeps its checkpoint in `directory`. Throws std::invalid_argument on parameters no mission
    // can run with, or a mission that does not load.
    Supervisor(std::string executable, const std::filesystem::path &directory);

    // Between spins, on the same thread: starts, watches and replaces the mission process.
    void step();
    // Stops the mission process, and waits for it to have stopped the vehicle.
    void stop();
    // For good: what is left of the run is not to be carried on with.
    void forget();

   private:
    std::vector<std::string> command(const std::string &node, const std::vector<std::string> &with,
                                     const std::vector<std::string> &more) const;
    // Whether the mission's trees load, tried in a process of its own that logs why not.
    bool loads(const MissionParameters &with) const;
    rcl_interfaces::msg::SetParametersResult change(const std::vector<rclcpp::Parameter> &changes);
    // Tells what the next release runs.
    void announce();
    void begin(std::int64_t release);
    // Nothing if this run has not got one yet.
    std::optional<Checkpoint> progress() const;
    void launch(const std::optional<Checkpoint> &from);
    void look_after();
    void watch_files();

    std::string executable;
    std::filesystem::path checkpoint;
    MissionParameters parameters;

    std::optional<bool> killed;
    // Stamps of the pose resets that began runs: one not started yet, and the one going on.
    std::optional<std::int64_t> release;
    std::int64_t run = 0;
    pid_t child = -1;
    bool died = false;
    int relaunches = 0;

    // Each file a mission may use, and when it was last written.
    using Files = std::map<std::filesystem::path, std::filesystem::file_time_type>;
    Files files() const;
    Files checked;
    std::chrono::steady_clock::time_point next_look;

    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr kill_subscription;
    rclcpp::Subscription<sub_control_interfaces::msg::PoseReset>::SharedPtr reset_subscription;
    rclcpp::Publisher<sub_mission_interfaces::msg::MissionStatus>::SharedPtr status_publisher;
    OnSetParametersCallbackHandle::SharedPtr on_change;
};
