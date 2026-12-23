#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

// How one Task of the tree went. `state` is a TaskStatus state.
struct TaskRecord {
    std::string name;
    std::uint8_t state = 0;
    double duration = 0.0;  // s
    // Times the mission process died while this was the innermost task running.
    int crashes = 0;
};

// What a run has done, on disk, so that a mission process that dies can be replaced by one that carries on.
struct Checkpoint {
    std::int64_t run = 0;                // stamp of the pose reset that began the run, ns
    std::int64_t started = 0;            // when the clock of the run started, ns of ROS time
    bool over = false;                   // the mission has ended: nothing to carry on with
    std::uint32_t resets = 0;            // count of the last pose reset followed
    std::vector<std::string> arguments;  // of the process: the run goes on with the parameters of its release
    std::array<double, 3> odom{};        // x, y and yaw of odom's origin in the run's first frame
    std::deque<TaskRecord> tasks;        // in the order they were first met
    std::set<std::string> spent;         // payload that is gone: torpedo_0
    std::map<std::string, std::variant<double, std::string>> blackboard;

    // Replaces the file in one step, so a reader never finds half of one. Throws std::runtime_error.
    void save(const std::string &path) const;
    // Nothing if there is no file or it cannot be read.
    static std::optional<Checkpoint> load(const std::string &path);
};
