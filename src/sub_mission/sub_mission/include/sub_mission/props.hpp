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

// Where the prop's frame is. Upright: a rotation about z only.
Pose origin(const Prop &prop);

// How well the prop's place is known: the standard deviation across the water, in the worst direction, m.
double sigma(const Prop &prop);

// What was read off the prop, e.g. the gate's left_panel; empty if nothing.
std::string label(const Prop &prop, const std::string &key);
// The role whose pictures hang on the gate's left, by its panels. One is enough: the other role's is on the other side.
// Empty while none was read.
std::string leftPanel(const Prop &gate);

// Whether `name` is `pattern`, or starts with it if it ends in *: bin_*.
bool matches(const std::string &pattern, const std::string &name);

// The props one topic reports. Each message is its publisher's whole set, so what it drops is gone. But a publisher
// that died and came back knows nothing yet: what the last one had seen stays until the new one has seen it too.
class PropSet {
   public:
    using Publisher = std::array<std::uint8_t, RMW_GID_STORAGE_SIZE>;

    void update(const std::vector<Prop> &props, const Publisher &publisher);
    void clear();

    // The best known, seen at least `min_seen` times; 0 takes one that is only on the course map.
    const Prop *find(const std::string &name, unsigned min_seen) const;
    // The name of every prop heard of.
    std::set<std::string> names() const;

    // When the last message came, on MissionClock::unpaused().
    std::optional<MissionClock::time_point> heard;

   private:
    std::map<std::string, Prop> latest;
    std::map<std::string, Prop> remembered;
    Publisher publisher{};
};

}  // namespace sub_mission
