#pragma once

#include <chrono>

#include "rclcpp/clock.hpp"

namespace sub_mission {

// Stands still while the mission is paused, so that a sub_control that comes back costs no deadline.
class MissionClock {
   public:
    using duration = std::chrono::nanoseconds;
    using rep = duration::rep;
    using period = duration::period;
    using time_point = std::chrono::time_point<MissionClock>;
    static constexpr bool is_steady = false;

    static void follow(rclcpp::Clock::SharedPtr clock);

    static time_point now();
    static time_point unpaused();
    static void pause();
    static void resume();
};

inline double to_seconds(const MissionClock::duration duration) {
    return std::chrono::duration<double>(duration).count();
}

}
