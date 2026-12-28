#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>

#include "motion.hpp"

namespace sub_mission {

// A pole between the plates of the frame only comes out the way it went in.
class Retreat {
   public:
    explicit Retreat(Vehicle& vehicle) : vehicle_(vehicle) {}

    void reset() { stage_ = Stage::NONE; }
    bool is_under_way() const { return stage_ != Stage::NONE; }

    void begin(const Point& target, const double tolerance) {
        const auto [x, y] = vehicle_.place();
        const double z = vehicle_.measured()[Z];
        // Kept from its depth as well, it lies on something, or under.
        const double kept = vehicle_.target(Z) - z;
        clear_z_ = std::fabs(kept) > PROGRESS && !vehicle_.is_surfacing() ? z - std::copysign(RISE, kept) : UNSET;
        const double dx = std::isfinite(target.x) ? target.x - x : 0.0;
        const double dy = std::isfinite(target.y) ? target.y - y : 0.0;
        if (std::hypot(dx, dy) < tolerance) {
            go_astern();
            return;
        }
        stage_ = Stage::THE_WAY_IT_CAME;
        const double share = AWAY / std::max(std::hypot(dx, dy), AWAY);
        go_to({x - share * dx, y - share * dy});
    }

    bool go_on() {
        const auto progress = vehicle_.progress(id_, HORIZONTAL);
        const bool moves = progress == Vehicle::Progress::PENDING || progress == Vehicle::Progress::MOVING;
        if (moves && MissionClock::now() < deadline_) {
            return true;
        }
        const bool is_caught = vehicle_.distance(HORIZONTAL) > AWAY / 2.0;
        if (stage_ == Stage::THE_WAY_IT_CAME && is_caught) {
            go_astern();
            return true;
        }
        return false;
    }

   private:
    enum class Stage { NONE, THE_WAY_IT_CAME, ASTERN };
    static constexpr double AWAY = 0.5;   // [m]
    static constexpr double RISE = 0.15;  // [m]
    static constexpr std::chrono::seconds TIME_LIMIT{5};

    void go_astern() {
        stage_ = Stage::ASTERN;
        const auto [x, y] = vehicle_.place();
        const double yaw = vehicle_.measured()[YAW];
        go_to({x - AWAY * std::cos(yaw), y - AWAY * std::sin(yaw)});
    }

    void go_to(const Point& to) {
        id_ = vehicle_.move_to({to.x, to.y, clear_z_, UNSET, UNSET, vehicle_.measured()[YAW]});
        deadline_ = MissionClock::now() + TIME_LIMIT;
    }

    Vehicle& vehicle_;
    Stage stage_ = Stage::NONE;
    double clear_z_ = UNSET;
    std::uint64_t id_ = 0;
    MissionClock::time_point deadline_;
};

}
