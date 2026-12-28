#pragma once

#include <array>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "game.hpp"
#include "geometry.hpp"

constexpr double NEVER = std::numeric_limits<double>::infinity();  // [s]

// By name, in the start frame: x towards the gate, y left, z = 0 at the surface. A prop's x leads through it.
using Props = std::map<std::string, Place>;

// The gate is given from the start, and the rest from the gate.
struct Layout {
    std::string name;
    Place gate;
    Place slalom;
    std::array<std::array<double, 2>, 3> rows;  // each red pole from the first, along the slalom
    std::array<Place, 2> paths;
    Place bins;
    Place board;
    Place octagon;
};

// Of sub_sim's config/courses.yaml; M1 to M4 are those of 2026, as a team measured them.
extern const std::vector<Layout> LAYOUTS;

struct Errors {
    Place start;
    double bearing = 0.0;  // [rad]
    double gyro_scale = 0.0;
    double gyro_drift = 0.0;  // [rad/s]
    double dvl_scale = 0.0;
    double dvl_turn = 0.0;            // [rad]
    double gaps = 0.0;                // [1/min]
    double gap = 3.0;                 // [s]
    std::array<double, 3> cameras{};  // [rad]
    double focal = 0.0;
    double late = 0.0;              // [s]
    std::array<double, 2> tubes{};  // [rad]
    double scatter = 0.0;           // [rad]
};

struct Wall {
    double towards;  // [rad]
    double away;     // [m]
};

struct Scenario {
    std::string mission = "competition";
    std::string role = "SURVEY";
    std::string left_role;  // on the gate's left, if the crew says so
    bool heading_known = true;
    double run_time = game_number("limits.run_time");  // [s]
    // [m], base_link's z
    double ceiling = -0.55;
    double floor = 0.4 - game_number("pool.depth");
    std::vector<std::string> capabilities = {"torpedoes", "droppers"};

    std::string layout = "D";
    bool mirrored = false;  // left is right, on the vehicle as well
    std::optional<Place> gate;
    std::vector<Wall> walls;
    bool swapped = false;    // SEARCH is on the left of the gate, and the board is its second version
    double turned = 0.0;     // [rad], by the coin flip, of the gate from the heading at the release
    double moved = 0.0;      // [m]
    double moved_up = 0.0;   // [m]
    double moved_yaw = 0.0;  // [rad]
    std::map<std::string, std::array<double, 2>> shifted;  // [m]
    unsigned seed = 1;

    double map_error = 0.25;  // [m]
    double map_sigma = 0.5;   // [m]

    // By prefixes of names; "" is everything.
    std::set<std::string> unseen;
    std::map<std::string, double> late;  // [s]
    std::map<std::string, double> gone;  // [s]
    double dark_from = NEVER;            // [s]
    double dark_to = NEVER;
    // The chance of a thing in one look, by the longest prefix. "panel": a picture on the gate; "print": on the board.
    std::map<std::string, double> recall;
    double gate_range = 10.0;  // [m]
    double clarity = 1.0;
    bool panels = true;
    bool board_read = true;     // the board's version can
    bool next_octagon = false;  // another course's octagon has been seen, and ours not yet
    bool misnamed = false;      // a lone crate is taken for its role's other one, and places all of them
    double too_high = 0.0;      // [m]
    Props ghosts;               // from the gate: taken for props until looked at from close by

    Errors errors;
    double drift = 0.01;
    double speed = 0.55;        // [m/s]
    double dvl_period = NEVER;  // [s]
    double dvl_off = 5.0;       // [s]
    std::set<std::string> jammed;
    double caught_from = NEVER;  // s, held where it is, as by a rope
    double caught_to = NEVER;
    bool passed_gate = false;
    std::vector<double> crashes;  // [s]
    std::function<void(double)> meanwhile;
};

// key=value words; `head_err` and `wall` are in degrees. Throws std::invalid_argument.
Scenario scenario_of(const std::string& words);

// Within the limits of sub_sim's conditions/pool.yaml, with networks that recognize little.
Scenario pool(unsigned seed);

Layout layout_of(const Scenario& scenario);
