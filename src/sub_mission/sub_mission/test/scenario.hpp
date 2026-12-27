#pragma once

// What a mission is flown over: where things stand, what is wrong with that, and what the crew says of it.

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

constexpr double NEVER = std::numeric_limits<double>::infinity();  // s

// By name, in the start frame: x towards the gate, y left, z = 0 at the surface. A prop's x leads through it.
using Props = std::map<std::string, Place>;

// Where things are, the gate from the start and the rest from the gate.
struct Layout {
    std::string name;
    Place gate;
    Place slalom;                               // the first row
    std::array<std::array<double, 2>, 3> rows;  // each red pole from the first, along the slalom
    std::array<Place, 2> paths;
    Place bins;
    Place board;
    Place octagon;
};

// The simulator's courses (woollett.scn.j2): the finals' three and the semi-finals' A, and the four of the 2026 event
// as a team measured them.
extern const std::vector<Layout> LAYOUTS;

// What is off in a pool, whoever looks: the vehicle's own numbers and the crew's.
struct Errors {
    Place start;                      // where the vehicle is released, from where it was meant to be
    double bearing = 0.0;             // rad, of the gate's as the crew types it in
    double gyro_scale = 0.0;          // of a turn
    double gyro_drift = 0.0;          // rad/s
    double dvl_scale = 0.0;           // of the way
    double dvl_turn = 0.0;            // rad, of its mount
    double gaps = 0.0;                // 1/min: the DVL loses the bottom
    double gap = 3.0;                 // s, for so long
    std::array<double, 3> cameras{};  // rad about x, y and z, of their mounts
    double focal = 0.0;               // of their focal length
    double late = 0.0;                // s, of their stamps
    std::array<double, 2> tubes{};    // rad to the left and up
    double scatter = 0.0;             // rad at most, of each shot, on top of that
};

// A wall of the pool, seen from where the gate should stand.
struct Wall {
    double towards;  // rad, from the way through the gate
    double away;     // m
};

struct Scenario {
    // --- The mission, and what the crew tells it
    std::string mission = "competition";  // or a tree of its own: <Move .../>
    std::string role = "SURVEY";
    std::string left_role;  // whose pictures hang on the gate's left, if the crew says so
    bool heading_known = true;
    double run_time = game_number("limits.run_time");  // s
    double start_delay = 0.0;                          // s
    // Where base_link's z has to stay, m: the floor as launch works it out.
    double ceiling = -0.55;
    double floor = 0.4 - game_number("pool.depth");
    std::vector<std::string> capabilities = {"torpedoes", "droppers"};

    // --- The course
    std::string layout = "D";
    bool mirrored = false;      // left is right, on the vehicle as well
    std::optional<Place> gate;  // from the start, in place of the layout's
    std::vector<Wall> walls;
    bool swapped = false;    // SEARCH is on the left of the gate, and the board is its second version
    double turned = 0.0;     // rad, by the coin flip: the gate's bearing from the heading at the release
    double moved = 0.0;      // m: how far things stand from where the map has them, at most
    double moved_up = 0.0;   // m
    double moved_yaw = 0.0;  // rad
    std::map<std::string, std::array<double, 2>> shifted;  // m along x and y, on top of that: slalom_, torpedo_board
    unsigned seed = 1;

    // --- The course map
    double map_error = 0.25;  // m; no map if negative
    double map_sigma = 0.5;   // m, that it admits to

    // --- What sub_vision recognizes. Things are named by prefixes, and "" is everything.
    std::set<std::string> unseen;
    std::map<std::string, double> late;  // s, from when on it is seen
    std::map<std::string, double> gone;  // s, until when
    double dark_from = NEVER;            // s: sub_vision says nothing
    double dark_to = NEVER;
    // The chance of a thing in one look; the longest prefix counts. "panel" is a picture on the gate, "print" those on
    // the board.
    std::map<std::string, double> recall;
    double gate_range = 10.0;   // m, from which the gate is recognized
    double clarity = 1.0;       // of the water: how much it leaves of this and the other ranges
    bool panels = true;         // the gate's can be read
    bool board_read = true;     // the board's version can
    bool next_octagon = false;  // another course's octagon has been seen, and ours not yet
    bool misnamed = false;      // a crate alone is taken for its role's other one, and places all of them
    double too_high = 0.0;      // m, that it takes the objects on the table to be
    Props ghosts;               // what it takes for a prop until it looks from close by, from the gate

    // --- The vehicle
    Errors errors;
    double drift = 0.01;           // of the way it has come
    double speed = 0.55;           // m/s, and the other axes in proportion
    double dvl_period = NEVER;     // s, in the first `dvl_off` of which there is none
    double dvl_off = 5.0;          // s
    std::set<std::string> jammed;  // what does not let go: torpedo_0, marker_1
    double caught_from = NEVER;    // s: it is held where it is, as by a rope
    double caught_to = NEVER;
    bool passed_gate = false;               // before the mission begins
    std::vector<double> crashes;            // s of the run, of the mission process
    std::function<void(double)> meanwhile;  // at every step, given the s of the run
};

// Of key=value words. Several of a kind may follow each other: unseen=gate unseen=slalom_. `head_err` and `wall` are in
// degrees. Throws std::invalid_argument.
Scenario scenario_of(const std::string &words);

// A run as it may turn out at the pool, by what sub_sim's conditions/pool.yaml has for it: each error somewhere within
// its limit, either way, and networks that recognize little but the board's openings.
Scenario pool(unsigned seed);

// With its gate where the scenario has it.
Layout layout_of(const Scenario &scenario);
