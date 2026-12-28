#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "rmw/types.h"
#include "sub_mission/mission_clock.hpp"
#include "sub_mission/vehicle.hpp"
#include "sub_vision_interfaces/msg/prop.hpp"

namespace sub_mission {

using Prop = sub_vision_interfaces::msg::Prop;

Pose origin(const Prop& prop);

// [m], one standard deviation across the water, in the worst direction.
double sigma(const Prop& prop);

std::string label(const Prop& prop, const std::string& key);

std::string left_panel(const Prop& gate);

// `pattern` is a name, or a prefix ending in *: bin_*.
bool matches(const std::string& pattern, const std::string& name);

// What sub_vision drops from a message is gone. What one that died had seen stays until the new one has seen it too.
class PropSet {
   public:
    using Publisher = std::array<std::uint8_t, RMW_GID_STORAGE_SIZE>;

    void update(const std::vector<Prop>& props, const Publisher& publisher);
    void clear();

    // Null if seen less than `min_seen` times; 0 takes one that is only on the course map.
    const Prop* find(const std::string& name, unsigned min_seen) const;
    std::set<std::string> names() const;
    const std::optional<MissionClock::time_point>& heard() const { return heard_; }

   private:
    std::map<std::string, Prop> latest_;
    std::map<std::string, Prop> remembered_;
    Publisher publisher_{};
    std::optional<MissionClock::time_point> heard_;
};

}
