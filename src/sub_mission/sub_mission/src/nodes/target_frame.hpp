#pragma once

#include <cmath>
#include <cstdint>
#include <string>

#include "motion.hpp"

namespace sub_mission {

class TargetFrame {
   public:
    bool choose(const std::string& name, const Mission& mission) {
        prop_.clear();
        pose_ = {};
        if (name == "odom") {
            return true;
        }
        if (name == "start") {
            const double heading = mission.parameters().start_heading;
            pose_[YAW] = std::isfinite(heading) ? heading : 0.0;
            return true;
        }
        if (name == "relative") {
            for (std::size_t axis = 0; axis < pose_.size(); ++axis) {
                pose_[axis] = mission.vehicle.target(axis);
            }
            return true;
        }
        const Prop* known = mission.surroundings.prop(name);
        if (known == nullptr) {
            return false;
        }
        prop_ = name;
        id_ = known->id;
        pose_ = first_ = origin(*known);
        return true;
    }

    // `max_shift` [m]; 0 follows it anywhere.
    bool follow(const Surroundings& surroundings, const double max_shift) {
        constexpr double SAME_PROP = 0.5;  // [m]
        const Prop* known = prop_.empty() ? nullptr : surroundings.prop(prop_);
        // Id 0 is only the course map's word: where the prop was last seen is better.
        if (known == nullptr || (known->id == 0 && id_ != 0)) {
            return true;
        }
        const Pose now = origin(*known);
        const auto shift = [&](const Pose& before) {
            return std::hypot(now[X] - before[X], now[Y] - before[Y], now[Z] - before[Z]);
        };
        // Another track of this name is another object, unless in the same place, or the last was only mapped.
        const bool is_another = known->id != id_ && id_ != 0 && shift(pose_) > SAME_PROP;
        if (is_another || (max_shift > 0.0 && shift(first_) > max_shift)) {
            return false;
        }
        id_ = known->id;
        pose_ = now;
        return true;
    }

    const Pose& pose() const { return pose_; }
    const std::string& prop() const { return prop_; }

   private:
    Pose pose_{};
    std::string prop_;  // empty: the frame stays where it is
    std::uint32_t id_ = 0;
    Pose first_{};
};

}
