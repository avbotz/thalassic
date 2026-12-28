#pragma once

#include <cstddef>
#include <vector>

#include "sub_mission/props.hpp"
#include "sub_mission/route.hpp"
#include "sub_mission/surroundings.hpp"

namespace sub_mission {

struct LaneGuess {
    double through = 0.0;  // 0 to 1, how likely the vehicle has been through the gate
    double left = 0.5;     // 0 to 1, how likely that was by the left lane
    Point next;

    std::vector<double> passes;  // [m]
    double along = 0.0;          // [m] one sigma of the gate's place, through it
    double across = 0.0;         // [m]
    std::size_t bumps = 0;
};

// `lane` [m] is from the divider to a lane's middle.
LaneGuess guess_lane(const Prop& gate, const Surroundings& surroundings, double lane);

}
