#include "sub_mission/mission_clock.hpp"

#include <atomic>
#include <limits>
#include <memory>
#include <thread>
#include <utility>

#include "rclcpp/rclcpp.hpp"

namespace sub_mission {

namespace {

// Sim clock, or null for the steady clock. Atomic: read from subscription threads; `owner` keeps it alive.
std::shared_ptr<rclcpp::Clock> owner;
std::atomic<rclcpp::Clock *> simulation_clock{nullptr};

constexpr auto RUNNING = std::numeric_limits<MissionClock::rep>::min();
std::atomic<MissionClock::rep> paused_since{RUNNING};
std::atomic<MissionClock::rep> spent_paused{0};

}  // namespace

void MissionClock::follow(rclcpp::Clock::SharedPtr clock, const bool sim_time) {
    simulation_clock.store(nullptr);
    owner = sim_time ? std::move(clock) : nullptr;
    simulation_clock.store(owner.get());
    paused_since = RUNNING;
    spent_paused = 0;
}

MissionClock::time_point MissionClock::unpaused() {
    if (rclcpp::Clock *clock = simulation_clock.load()) {
        return time_point(duration(clock->now().nanoseconds()));
    }
    return time_point(std::chrono::duration_cast<duration>(std::chrono::steady_clock::now().time_since_epoch()));
}

MissionClock::time_point MissionClock::now() {
    const rep since = paused_since;
    return (since == RUNNING ? unpaused() : time_point(duration(since))) - duration(spent_paused);
}

void MissionClock::sleep(const duration time) {
    if (!simulation_clock.load()) {
        std::this_thread::sleep_for(time);
        return;
    }
    // At most a second: the simulator may be paused, or gone.
    const time_point until = unpaused() + time;
    for (int waited = 0; waited < 1000 && unpaused() < until; ++waited) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void MissionClock::pause() {
    if (paused_since == RUNNING) {
        paused_since = unpaused().time_since_epoch().count();
    }
}

void MissionClock::resume() {
    if (paused_since != RUNNING) {
        spent_paused += unpaused().time_since_epoch().count() - paused_since;
        paused_since = RUNNING;
    }
}

}  // namespace sub_mission
