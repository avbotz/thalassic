#include "sub_mission/tasks.hpp"

#include <algorithm>
#include <ranges>
#include <utility>

#include "sub_mission_interfaces/msg/task_status.hpp"

namespace sub_mission {

using sub_mission_interfaces::msg::TaskStatus;

TaskRecord& TaskLog::at(const std::string& name) {
    const auto known = std::ranges::find(records_, name, &TaskRecord::name);
    return known != records_.end() ? *known : records_.emplace_back(TaskRecord{.name = name});
}

const TaskRecord* TaskLog::running() const {
    // An inner task is met after the outer one.
    for (const TaskRecord& record : records_ | std::views::reverse) {
        if (record.state == TaskStatus::RUNNING) {
            return &record;
        }
    }
    return nullptr;
}

void TaskLog::take_over(std::deque<TaskRecord> records) {
    records_ = std::move(records);
    if (const TaskRecord* culprit = running()) {
        ++at(culprit->name).crashes;
    }
    for (TaskRecord& record : records_) {
        record.state = record.state == TaskStatus::RUNNING ? std::uint8_t{TaskStatus::PENDING} : record.state;
    }
}

}
