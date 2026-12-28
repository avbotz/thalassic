#include "sub_mission/mission_clock.hpp"

#include <optional>
#include <utility>

namespace sub_mission {

namespace {

rclcpp::Clock::SharedPtr source;
std::optional<MissionClock::time_point> paused_since;
MissionClock::duration spent_paused{0};

}

void MissionClock::follow(rclcpp::Clock::SharedPtr clock) {
    source = std::move(clock);
    paused_since.reset();
    spent_paused = duration(0);
}

MissionClock::time_point MissionClock::unpaused() { return time_point(duration(source->now().nanoseconds())); }

MissionClock::time_point MissionClock::now() { return paused_since.value_or(unpaused()) - spent_paused; }

void MissionClock::pause() { paused_since = paused_since.value_or(unpaused()); }

void MissionClock::resume() {
    if (paused_since) {
        spent_paused += unpaused() - *std::exchange(paused_since, std::nullopt);
    }
}

}
