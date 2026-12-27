#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "sub_mission/route.hpp"

namespace sub_mission {

// What a mission waits for, as its status says, until it has heard of the release that its supervisor started it for.
inline constexpr std::string_view RELEASE = "the kill switch release";

// Writes a file in one step, so that a reader never finds half of one. Throws std::runtime_error.
void replaceFile(const std::string &path, const std::string &text);

// How one Task of the tree went. `state` is a TaskStatus state.
struct TaskRecord {
    std::string name;
    std::uint8_t state = 0;
    double duration = 0.0;  // s
    // Times the mission process died while this was the innermost task running.
    int crashes = 0;
    bool operator==(const TaskRecord &) const = default;
};

// What a run has done, on disk, so that a mission process that dies can be replaced by one that carries on.
struct Checkpoint {
    std::int64_t run = 0;                // stamp of the pose reset that began the run, ns
    std::int64_t started = 0;            // when the clock of the run started, ns of ROS time
    bool over = false;                   // the mission has ended: nothing to carry on with
    std::uint32_t resets = 0;            // count of the last pose reset followed
    bool followed = false;               // sub_control has moved the vehicle for it, and has not been asked to let go
    std::vector<std::string> arguments;  // of the process: the run goes on with the parameters of its release
    std::array<double, 3> odom{};        // x, y and yaw of odom's origin in the run's first frame
    std::deque<TaskRecord> tasks;        // in the order they were first met
    std::set<std::string> spent;         // payload that is gone: torpedo_0
    std::vector<Point> bumps;            // where moves got stuck, in the run's first frame
    std::vector<Point> way;              // that the vehicle has come, in the same
    std::map<std::string, std::variant<double, std::string>> blackboard;
    bool operator==(const Checkpoint &) const = default;

    // Throws std::runtime_error.
    void save(const std::string &path) const;
    // Nothing if there is no file or it cannot be read.
    static std::optional<Checkpoint> load(const std::string &path);
};

}  // namespace sub_mission
