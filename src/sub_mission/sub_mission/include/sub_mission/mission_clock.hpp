#pragma once

#include <chrono>

#include "rclcpp/clock.hpp"

namespace sub_mission {

// Clock for mission waits (move timeouts, held velocities, task budgets): steady on the vehicle, sim time under
// use_sim_time so a slow or paused sim doesn't use up budgets. It stands still while the mission is paused, so a
// sub_control that goes and comes back costs no deadline. Waits on things outside the sim stay on steady_clock.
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
    // Pauses or not: for the run's 15 minutes, which go on, and for how old a message is.
    static time_point unpaused();
    // Paused or not. In simulation as long as simulated time takes, so a mission thinks as often however fast that
    // goes.
    static void sleep(duration time);
    static void pause();
    static void resume();
};

}  // namespace sub_mission
