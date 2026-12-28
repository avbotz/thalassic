#pragma once

#include <chrono>
#include <functional>
#include <limits>

#include "nodes.hpp"
#include "sub_mission/mission_clock.hpp"
#include "sub_mission/route.hpp"
#include "sub_mission/vehicle.hpp"

namespace sub_mission {

void register_move(BT::BehaviorTreeFactory& factory, Mission& mission);
void register_spin(BT::BehaviorTreeFactory& factory, Mission& mission);
void register_spiral(BT::BehaviorTreeFactory& factory, Mission& mission);
void register_surface(BT::BehaviorTreeFactory& factory, Mission& mission);

constexpr double FAR = std::numeric_limits<double>::infinity();

// From the hull's middle, 0.6 m from its corners: too wide for two slalom poles, or the gate.
constexpr double NARROW = 0.8;  // [m]

constexpr double RETARGET = 0.1;  // [m]

// Gaining less than this within STUCK_AFTER is being stuck.
constexpr double PROGRESS = 0.05;         // [m]
constexpr double ANGLE_PROGRESS = 0.052;  // [rad]
constexpr std::chrono::seconds STUCK_AFTER{8};

class Headway {
   public:
    void restart(const double so_far = -FAR) {
        best_ = so_far;
        since_ = MissionClock::now();
    }
    void note(const double so_far, const double step) {
        if (so_far > best_ + step) {
            restart(so_far);
        }
    }
    void wait() { since_ = MissionClock::now(); }
    MissionClock::duration idle() const { return MissionClock::now() - since_; }
    bool is_stuck() const { return idle() > STUCK_AFTER; }

   private:
    double best_ = -FAR;
    MissionClock::time_point since_;
};

Point what_stopped(const Vehicle& vehicle, const Point& target);

}
