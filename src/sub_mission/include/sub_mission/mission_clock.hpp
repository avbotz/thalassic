#pragma once

#include <chrono>

#include "rclcpp/clock.hpp"

// Clock for mission waits (move timeouts, held velocities, detection age): steady on the vehicle, sim time under
// use_sim_time so a slow or paused sim doesn't use up budgets. Waits on things outside the sim stay on steady_clock.
class MissionClock {
   public:
    using duration = std::chrono::nanoseconds;
    using rep = duration::rep;
    using period = duration::period;
    using time_point = std::chrono::time_point<MissionClock>;
    static constexpr bool is_steady = false;

    // Uses `clock` if `sim_time`, else the steady clock. Call once, before anything reads the time.
    static void follow(rclcpp::Clock::SharedPtr clock, bool sim_time);

    static time_point now();
};
