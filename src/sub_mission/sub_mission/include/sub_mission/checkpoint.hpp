#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include "sub_mission/parameters.hpp"
#include "sub_mission/route.hpp"
#include "sub_mission/tasks.hpp"

namespace sub_mission {

using BlackboardEntries = std::map<std::string, std::variant<double, std::string>>;

struct RunRecord {
    std::int64_t started = 0;  // [ns] of ROS time
    int crashes = 0;
    std::uint32_t pose_resets = 0;
    bool has_moved_vehicle = false;
    MissionParameters parameters;
    std::array<double, 3> odom{};  // x, y and yaw of odom's origin in the run's frame
    std::deque<TaskRecord> tasks;
    std::set<std::string> spent;
    std::vector<Point> bumps;
    std::vector<Point> way;
    BlackboardEntries blackboard;
};

struct Checkpoint {
    MissionParameters next;
    std::int64_t release = 0;  // ns, stamp of the pose reset that began the last run, which is over without `run`
    std::optional<RunRecord> run;

    void save(const std::filesystem::path& file) const;
    // Also empty if the file cannot be read.
    static std::optional<Checkpoint> load(const std::filesystem::path& file);
};

}
