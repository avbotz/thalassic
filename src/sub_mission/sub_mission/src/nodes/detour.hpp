#pragma once

#include <algorithm>
#include <chrono>
#include <vector>

#include "motion.hpp"

namespace sub_mission {

class Detour {
   public:
    Detour(const Vehicle& vehicle, const Surroundings& surroundings) : vehicle_(vehicle), surroundings_(surroundings) {}

    void reset() { way_.clear(); }

    Point next_corner(const Point& end) {
        if (way_.empty() || (way_ = way_to(end, room_)).empty()) {
            choose_way_to(end);
        }
        going_to_ = way_.front();
        return going_to_;
    }

    bool needs_another_leg(const Point& end) {
        if (MissionClock::now() - planned_ <= PLAN_EVERY) {
            return false;
        }
        planned_ = MissionClock::now();
        const std::vector<Point> way = way_to(end, room_);
        const bool reaches_last_leg = way.size() == 1 && way_.size() > 1;
        if (way.empty() || reaches_last_leg || distance(way.front(), going_to_) > RETARGET) {
            return true;
        }
        way_ = way;
        return false;
    }

    bool is_on_last_leg() const { return way_.size() < 2; }
    double length() const { return sub_mission::length(vehicle_.place(), way_); }

   private:
    static constexpr std::chrono::milliseconds PLAN_EVERY{250};
    static constexpr double DOUBT = 0.5;  // [m]

    // `room` [m] beside it, less where it ends; empty if there is no such way.
    std::vector<Point> way_to(const Point& end, const double room) const {
        std::vector<Obstacle> obstacles =
            surroundings_.obstacles(vehicle_.lowest_z(), room, room > NARROW ? DOUBT : 0.0);
        for (Obstacle& one : obstacles) {
            one.berth = std::min(one.berth, std::max(one.radius + NARROW, 0.8 * distance(one.at, end)));
        }
        return route(vehicle_.place(), end, obstacles);
    }

    // By the way home, odometry may be half a meter off.
    void choose_way_to(const Point& end) {
        room_ = NARROW;
        way_ = way_to(end, room_);
        if (way_.empty()) {
            way_ = {end};
            return;
        }
        const double enough = 1.25 * length() + 1.0;
        for (const double wider : {3.0, 2.0, 1.4, 1.0}) {
            const std::vector<Point> way = way_to(end, wider);
            if (!way.empty() && sub_mission::length(vehicle_.place(), way) < enough) {
                room_ = wider;
                way_ = way;
                return;
            }
        }
    }

    const Vehicle& vehicle_;
    const Surroundings& surroundings_;
    std::vector<Point> way_;
    double room_ = NARROW;  // [m]
    Point going_to_{};
    MissionClock::time_point planned_;
};

}
