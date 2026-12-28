#pragma once

#include <algorithm>
#include <cmath>

#include "motion.hpp"

namespace sub_mission {

// Being sent one way after another is no progress.
class Approach {
   public:
    void restart(const Vehicle& vehicle) {
        gone_ = turned_ = 0.0;
        counted_from_ = vehicle.measured();
        headway_.restart();
    }

    void retarget() { to_go_ = to_turn_ = FAR; }

    void measure(const Vehicle& vehicle, const Axes& axes, const double tolerance, const double speed) {
        constexpr double FAR_OFF = 1.0;       // [m]
        constexpr double FAR_PROGRESS = 0.4;  // [m]
        constexpr double CLOSE_BY = 0.1;      // [m]
        const double distance = vehicle.distance(axes);
        const double angle = vehicle.angle(axes);
        gone_ += std::isfinite(to_go_) ? to_go_ - distance : 0.0;
        turned_ += std::isfinite(to_turn_) ? to_turn_ - angle : 0.0;
        to_go_ = distance;
        to_turn_ = angle;
        const bool is_close =
            distance <= std::clamp(tolerance, CLOSE_BY, POSITION_TOLERANCE) && angle <= ANGLE_TOLERANCE;
        const double step = distance > FAR_OFF ? std::max(PROGRESS, FAR_PROGRESS * speed) : PROGRESS;
        const Pose& pose = vehicle.measured();
        // Moving to and fro, it is still held.
        const double moved =
            std::hypot(pose[X] - counted_from_[X], pose[Y] - counted_from_[Y], pose[Z] - counted_from_[Z]);
        if (is_close || (gone_ > step && moved > step) ||
            (distance <= POSITION_TOLERANCE && turned_ > ANGLE_PROGRESS)) {
            restart(vehicle);
        }
    }

    bool is_stuck() const { return headway_.is_stuck(); }

   private:
    double to_go_ = FAR, to_turn_ = FAR;  // [m]
    double gone_ = 0.0, turned_ = 0.0;
    Pose counted_from_{};
    Headway headway_;
};

}
