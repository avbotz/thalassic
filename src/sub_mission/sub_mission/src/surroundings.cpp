#include "sub_mission/surroundings.hpp"

#include <algorithm>
#include <utility>

namespace sub_mission {

namespace {

constexpr double HULL_DRAFT = 0.3;  // [m]
constexpr std::size_t MAX_WAY_POINTS = 400;

}

void Surroundings::clear() {
    props_.clear();
    restore({}, {});
}

void Surroundings::restore(std::vector<Point> bumps, std::vector<Point> way) {
    bumps_ = std::move(bumps);
    way_ = std::move(way);
    way_step_ = FINEST_STEP;
}

void Surroundings::update_props(const std::vector<Prop>& props, const PropSet::Publisher& publisher) {
    props_.update(props, publisher);
}

std::vector<Obstacle> Surroundings::obstacles(const double lowest_z, const double room, const double doubt) const {
    std::vector<Obstacle> found;
    const std::set<std::string> names = prop_names();
    for (const Solid& solid : solids_) {
        for (const std::string& name : names) {
            const Prop* known = matches(solid.prop, name) ? prop(name) : nullptr;
            if (known != nullptr && origin(*known)[Z] + solid.top + HULL_DRAFT > lowest_z) {
                const Pose at = out_of(origin(*known), {0.0, solid.left, 0.0, 0.0, 0.0, 0.0});
                found.push_back({{at[X], at[Y]}, solid.radius, solid.radius + room + std::min(sigma(*known), doubt)});
            }
        }
    }
    for (const Point& bump : bumps_) {
        found.push_back({bump, 0.0, room});
    }
    return found;
}

void Surroundings::add_to_way(const Point& at) {
    if (!way_.empty() && distance(way_.back(), at) <= way_step_) {
        return;
    }
    way_.push_back(at);
    if (way_.size() > MAX_WAY_POINTS) {
        way_step_ *= 2.0;
        std::ranges::for_each(std::exchange(way_, {}), [this](const Point& point) { add_to_way(point); });
    }
}

}
