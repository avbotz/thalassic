#pragma once

#include <cstdint>
#include <deque>
#include <string>

namespace sub_mission {

struct TaskRecord {
    std::string name;
    std::uint8_t state = 0;  // a TaskStatus state
    double duration = 0.0;   // [s]
    int crashes = 0;
};

class TaskLog {
   public:
    // The reference stays valid.
    TaskRecord& at(const std::string& name);
    const std::deque<TaskRecord>& records() const { return records_; }
    const TaskRecord* running() const;
    void take_over(std::deque<TaskRecord> records);

   private:
    std::deque<TaskRecord> records_;
};

}
