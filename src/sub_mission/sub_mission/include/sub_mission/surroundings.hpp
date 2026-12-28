#pragma once

#include <set>
#include <string>
#include <utility>
#include <vector>

#include "sub_mission/parameters.hpp"
#include "sub_mission/props.hpp"
#include "sub_mission/route.hpp"

namespace sub_mission {

// In the run's first frame.
class Surroundings {
   public:
    void clear();
    void set_solids(std::vector<Solid> solids) { solids_ = std::move(solids); }
    const std::vector<Solid>& solids() const { return solids_; }

    void update_props(const std::vector<Prop>& props, const PropSet::Publisher& publisher);
    // Null if unknown; `min_seen` 0 takes one that is only on the course map.
    const Prop* prop(const std::string& name, unsigned min_seen = 0) const { return props_.find(name, min_seen); }
    std::set<std::string> prop_names() const { return props_.names(); }
    const std::optional<MissionClock::time_point>& props_heard() const { return props_.heard(); }

    // m: `room` around a vehicle at `lowest_z`, and up to `doubt` more where a place is uncertain.
    std::vector<Obstacle> obstacles(double lowest_z, double room, double doubt) const;

    void add_bump(const Point& bump) { bumps_.push_back(bump); }
    const std::vector<Point>& bumps() const { return bumps_; }

    void add_to_way(const Point& at);
    const std::vector<Point>& way() const { return way_; }

    void restore(std::vector<Point> bumps, std::vector<Point> way);

   private:
    static constexpr double FINEST_STEP = 0.1;  // [m]

    std::vector<Solid> solids_;
    PropSet props_;
    std::vector<Point> bumps_;
    std::vector<Point> way_;
    double way_step_ = FINEST_STEP;  // [m]
};

}
