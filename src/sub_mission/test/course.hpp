#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "fixture.hpp"

// A course and a vehicle to fly whole missions with, in place of the simulator: a mission takes a second. The vehicle
// goes to its targets at sub_control's speeds, sub_vision says what the cameras would show it, and a referee keeps the
// score by the handbook. All in the start frame: x towards the gate, y left, z = 0 at the surface.

struct Place {
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;
};

// Where things are, the gate from the start and the rest from the gate.
struct Layout {
    std::string name;
    Place gate;
    Place slalom;                               // the first row
    std::array<std::array<double, 2>, 3> rows;  // each red pole from the first, along the slalom
    std::array<Place, 2> paths;
    Place bins, board, octagon;
};

// The simulator's courses (woollett.scn.j2): the finals' three and the semi-finals' A, and the four of the 2026 event
// as a team measured them.
inline const std::vector<Layout> LAYOUTS = {
    {"A",
     {3.11, 0.21, 0.5},
     {4.93, 3.08, -0.5},
     {{{0.0, 0.0}, {2.0, 1.0}, {4.0, 0.4}}},
     {{{2.16, 0.13, 0.32}, {10.26, 2.42, 1.16}}},
     {13.54, 10.03, 0.5},
     {13.62, -1.59, -0.5},
     {20.86, 6.10, 1.0}},
    {"C",
     {2.70, 1.04, 0.0},
     {2.67, 2.33, 0.0},
     {{{0.0, 0.0}, {2.0, 1.0}, {4.0, 0.4}}},
     {{{1.67, 0.23, 0.25}, {7.67, 2.10, -1.86}}},
     {6.01, -3.38, 2.0},
     {11.12, -3.31, -0.3},
     {15.81, 4.02, 0.0}},
    {"D",
     {2.85, 0.0, 0.0},
     {2.37, 1.41, 0.0},
     {{{0.0, 0.0}, {2.0, 1.0}, {4.0, 0.4}}},
     {{{1.54, 0.98, 0.64}, {7.37, 1.29, -1.52}}},
     {7.52, -1.67, 2.6},
     {12.70, 0.25, 0.24},
     {15.68, 4.37, 0.0}},
    {"M1",
     {4.80, 0.50, 0.0},
     {3.50, 2.80, 0.47},
     {{{0.0, 0.0}, {2.3, 1.0}, {4.2, 0.2}}},
     {{{1.60, 1.00, 0.70}, {7.60, 5.80, 1.32}}},
     {8.60, 14.60, 1.3},
     {13.60, 4.70, 0.2},
     {14.50, 11.30, 0.4}},
    {"M2",
     {4.97, 0.00, 0.07},
     {3.52, 0.37, 0.01},
     {{{0.0, 0.0}, {2.55, 0.95}, {4.34, -0.12}}},
     {{{1.79, 0.19, 0.10}, {8.86, 0.29, -1.29}}},
     {10.30, -4.63, -2.61},
     {12.06, 3.91, 0.10},
     {14.28, 0.29, 0.77}},
    {"M3",
     {4.78, 0.00, 0.27},
     {3.90, 2.86, 0.01},
     {{{0.0, 0.0}, {2.04, -0.26}, {4.36, 0.23}}},
     {{{1.45, 1.06, 0.63}, {9.26, 3.13, -0.71}}},
     {14.22, -1.18, 2.52},
     {12.42, 5.79, 0.27},
     {14.88, 2.05, -0.01}},
    {"M4",
     {4.56, 0.00, 0.00},
     {4.21, -0.12, -0.03},
     {{{0.0, 0.0}, {1.97, -1.41}, {4.11, 0.15}}},
     {{{1.80, -0.05, -0.03}, {9.32, -0.10, -1.27}}},
     {10.83, -4.96, -2.83},
     {13.96, 3.95, 0.35},
     {14.56, -1.87, -1.58}},
    {"semi_A",
     {2.46, 0.00, -0.08},
     {3.60, -2.60, 0.0},
     {{{0.0, 0.0}, {2.0, 1.0}, {4.0, 0.4}}},
     {{{1.60, -0.10, -0.27}, {8.60, -1.61, 1.60}}},
     {8.39, 5.70, 1.00},
     {13.20, 5.29, 0.0},
     {15.90, -0.71, 1.57}},
};

// The second from the other side of the pool: once through the gate, all the rest lies behind the vehicle.
inline const Layout ACROSS = {"across",
                              {17.80, 0.00, 0.0},
                              {-2.67, -2.33, M_PI},
                              {{{0.0, 0.0}, {2.0, 1.0}, {4.0, 0.4}}},
                              {{{-1.67, -0.23, -2.89}, {-7.67, -2.10, 1.28}}},
                              {-6.01, 3.38, -1.14},
                              {-11.12, 3.31, 2.84},
                              {-15.81, -4.02, M_PI}};

// What is off in a pool, whoever looks: the vehicle's own numbers and the crew's. See pool() below.
struct Errors {
    Place start;                                // the vehicle's at the release, from where it was meant to be
    double bearing = 0.0;                       // rad; of what the crew types in as the gate's
    double gyro_scale = 0.0, gyro_drift = 0.0;  // of a turn; rad/s
    double dvl_scale = 0.0, dvl_turn = 0.0;     // of the way; rad, of its mount
    double gaps = 0.0, gap = 3.0;               // 1/min and s: the DVL loses the bottom
    std::array<double, 3> cameras{};            // rad about x, y and z, of their mounts
    double focal = 0.0, late = 0.0;             // of their focal length; s, of their stamps
    std::array<double, 2> tubes{};              // rad to the left and up
    double scatter = 0.0;                       // rad at most, of each shot, on top of that
};

// Of the pool, square to the way there from where the gate should stand: which way that is from the way through it,
// rad, and how far, m.
struct Wall {
    double towards, away;
};

struct Scenario {
    std::string mission = "competition";
    std::string role = "SURVEY";
    std::string left_role;  // whose pictures hang on the gate's left, if the crew says so
    std::string layout = "D";
    std::optional<Place> gate;  // from the start, in place of the layout's
    std::vector<Wall> walls;
    bool swapped = false;  // SEARCH is on the left of the gate, and the board is its second version
    double turned = 0.0;   // by the coin flip: the gate's bearing from the heading at the release
    bool heading_known = true;
    double map_error = 0.25;  // m; no map if negative
    double map_sigma = 0.5;   // m; what it admits to
    // How far things stand from where the map has them, at most: m across the water, m up and rad.
    double moved = 0.0, moved_up = 0.0, moved_yaw = 0.0;
    unsigned seed = 1;
    std::set<std::string> unseen;  // prefixes of what vision never sees; "" is everything
    // The chance to recognize a thing in one look (LOOK), by prefixes of its name, the longest counts. "panel" is a
    // picture on the gate, "print" those on the board.
    std::map<std::string, double> recall;
    double gate_range = 10.0;   // from which the gate is recognized, m
    double clarity = 1.0;       // of the water: how much it leaves of this and the other ranges
    bool panels = true;         // the gate's can be read
    bool board_read = true;     // the board's version can
    bool next_gate = false;     // another course's gate is in view, and ours is not until close by
    bool next_octagon = false;  // another course's octagon has been seen, and ours not yet
    std::string mistaken;       // a crate that vision puts where bin_SEARCH_2 is, until it looks from there
    bool misnamed = false;      // vision takes a crate alone for its role's other one, and places all of them by that
    double too_high = 0.0;      // m; that vision takes the objects on the table to be
    double drift = 0.01;        // of the distance travelled
    double speed = 0.55;        // m/s; and the other axes in proportion
    double run_time = 900.0;
    std::vector<std::string> capabilities = {"torpedoes", "droppers"};
    std::string pinger;  // which of torpedo_board and octagon it is by
    // What vision takes for a prop until it looks from close by: x and y past the gate, z, and the way it faces.
    std::map<std::string, Pose> ghosts;
    Errors errors;
    // At `t` seconds of the run, e.g. to break something.
    std::function<void(double t)> meanwhile;
};

// A run as it may turn out at the pool, by what sub_sim's conditions/pool.yaml has for it: each error somewhere within
// its limit, either way, and networks that recognize little but the board's openings.
inline Scenario pool(const unsigned seed) {
    constexpr double DEGREE = M_PI / 180.0;
    std::mt19937 random(~seed);  // another stream than the course's own
    const auto within = [&](const double limit) { return std::uniform_real_distribution(-limit, limit)(random); };
    Scenario scenario;
    scenario.seed = seed;
    scenario.layout = LAYOUTS[seed % LAYOUTS.size()].name;
    scenario.role = random() % 2 == 0 ? "SURVEY" : "SEARCH";
    scenario.swapped = random() % 2 == 0;
    scenario.turned = std::array{M_PI_2, -M_PI_2, M_PI, M_PI}[random() % 4];
    scenario.map_error = 0.0;
    scenario.moved = 0.5;
    scenario.moved_up = scenario.moved_yaw = 0.15;
    // Of a look, in which the front camera takes 1.6 frames. The four pictures on the gate, or the board, each count.
    scenario.recall = {{"", 0.03},        {"gate", 0.15},  {"panel", 0.12}, {"torpedo_board", 0.24},
                       {"opening_", 0.5}, {"print", 0.12}, {"bin_", 0.06}};
    scenario.drift = 0.0;
    scenario.errors = {.start = {within(0.3), within(0.3), within(10.0 * DEGREE)},
                       .bearing = within(10.0 * DEGREE),
                       .gyro_scale = within(0.003),
                       .gyro_drift = within(1.0 * DEGREE / 60.0),
                       .dvl_scale = within(0.01),
                       .dvl_turn = within(1.0 * DEGREE),
                       .gaps = 1.0,
                       .gap = 3.0,
                       .cameras = {within(1.0 * DEGREE), within(1.0 * DEGREE), within(1.0 * DEGREE)},
                       .focal = within(0.02),
                       .late = std::fabs(within(0.05)),
                       .tubes = {within(1.0 * DEGREE), within(1.0 * DEGREE)},
                       .scatter = 2.0 * DEGREE};
    // By sub_vision's code, from where the map was known to be in 71 recorded searches.
    scenario.misnamed = within(1.0) > 0.7;
    return scenario;
}

struct Award {
    std::string what;
    double points;
    double time;
};

// Changes of heading by 90 degrees; going back to the one before does not count.
struct QuarterTurns {
    int count = 0;

    void turn(const double by) {
        angle += by;
        for (const int step : {1, -1}) {
            const int reached = quarter + step;
            if (step * (angle - reached * M_PI_2) >= -0.17) {
                count += reached != before ? 1 : 0;
                before = std::exchange(quarter, reached);
            }
        }
    }

   private:
    double angle = 0.0;
    int quarter = 0;
    std::optional<int> before;
};

class Course {
   public:
    using SetpointMsg = Vehicle::SetpointMsg;

    static constexpr double DT = 0.05;         // s, a tick
    static constexpr int LOOK = 4;             // ticks from one look of the networks to the next
    static constexpr unsigned CONFIRMED = 5;   // sightings, before which sub_vision says nothing of a thing
    static constexpr double LOST_AFTER = 1.0;  // s
    static constexpr double PATIENCE = 10.0;   // s, where the course map has such a prop
    static constexpr double AFLOAT = -0.31;    // m, base_link's z
    static constexpr double FRAME_BOTTOM = 0.181;
    static constexpr double HULL_FRONT = 0.49, HULL_REAR = 0.46, HULL_SIDE = 0.36, HULL_TOP = 0.38, HULL_BOTTOM = 0.21;

    explicit Course(const Scenario &scenario) : scenario(scenario), layout(find(scenario)), random(scenario.seed) {
        const Place &start = scenario.errors.start;
        pose = {start.x, start.y, AFLOAT, 0.0, 0.0, normalizeAngle(start.yaw - scenario.turned)};
        reckoned = pose;
        targets_odom = estimate = {0.0, 0.0, AFLOAT, 0.0, 0.0, 0.0};
        mode.fill(SetpointMsg::POSITION);
        place();
        drawMap();
        move_props();
        for (const auto &[name, there] : scenario.ghosts) {
            ghosts[name] =
                outOf({props.at("gate")[X], props.at("gate")[Y], 0.0, 0.0, 0.0, props.at("gate")[YAW]}, there);
        }
        if (octagon_is_next) {
            tracks["octagon"] = {20, toOdom(outOf(props.at("gate"), {13.4, -8.7, 0.0, 0.0, 0.0, 0.0})), 0.1, ++last_id};
        }
        // From where it is put down, less how far to the side of x the drawing has the gate.
        const Pose &gate = props.at("gate");
        const double aside =
            std::atan2(gate[Y] - start.y, gate[X] - start.x) - std::atan2(layout.gate.y, layout.gate.x);
        bearing = normalizeAngle(aside + scenario.turned - start.yaw) + scenario.errors.bearing;
    }

    // What the mission is told and asks for goes through `node`. Several may fly one course, one after another.
    void connect(MissionNode &mission) {
        node = &mission;
        node->vehicle.on_sent = [this](const SetpointMsg &msg) { obey(msg); };
        taken_up = 0;
        sense();
        look();
    }

    void step() {
        time += DT;
        if (scenario.meanwhile) {
            scenario.meanwhile(time);
        }
        if (scenario.errors.gaps > 0.0 && time > bottom_lost && chance(scenario.errors.gaps / 60.0 * DT)) {
            bottom_lost = time + scenario.errors.gap;
        }
        const Pose before = pose;
        move();
        judge(before);
        sense();
        if (++ticks % LOOK == 0) {
            look();
        }
    }

    // The drivers.
    void drop(const int marker) {
        const Pose at = outOf(pose, {-0.3575, marker == 0 ? 0.193 : 0.225, 0.0, 0.0, 0.0, 0.0});
        std::string best = "beside the crates";
        double points = 0.0;
        for (const auto &[name, crate] : props) {
            const Pose off = into(crate, at);
            if (!name.starts_with("bin_") || std::max(std::fabs(off[X]), std::fabs(off[Y])) > 0.167 - 0.02) {
                continue;
            }
            const bool ours = name.starts_with("bin_" + role_taken);
            const bool first = ours && filled.insert(name).second;
            best = name;
            points = first ? 800.0 : 300.0;
        }
        award("marker " + std::to_string(marker), best, points);
    }

    void fire(const int torpedo) {
        const Pose tube = outOf(pose, {0.35, torpedo == 0 ? -0.009676 : 0.010095, -0.05146, 0.0, 0.0, 0.0});
        const Pose at = into(props.at("torpedo_board"), tube);
        const Errors &errors = scenario.errors;
        const double left = at[YAW] + errors.tubes[0] + within(errors.scatter);
        const double up = errors.tubes[1] + within(errors.scatter);
        const double range = -at[X] / std::cos(left);
        const double y = at[Y] + range * std::sin(left);
        const double z = at[Z] + range * std::tan(up);
        const double hull = -into(props.at("torpedo_board"), outOf(pose, {HULL_FRONT, 0, 0, 0, 0, 0}))[X];
        std::string best = "past the board";
        double points = 0.0;
        if (at[X] < 0.0 && std::cos(at[YAW]) > 0.7 && range < 1.7) {
            if (std::max(std::fabs(y), std::fabs(z)) < 0.3) {
                best = "the board";
                points = 300.0;
            }
            for (const auto &[name, opening] : props) {
                const double radius = name.ends_with("large") ? 0.0625 : 0.0495;
                const Pose off = into(props.at("torpedo_board"), opening);
                if (name.starts_with("opening_") && std::hypot(off[Y] - y, off[Z] - z) < radius - 0.0127) {
                    best = name;
                    points = 600.0;
                    points += hull >= 0.46 ? 400.0 : hull >= 0.3 ? 200.0 : 0.0;
                    shots.push_back(name);
                }
            }
        }
        award("torpedo " + std::to_string(torpedo), best, points);
        if (shots == std::vector<std::string>{"opening_" + role_taken + "_large", "opening_" + role_taken + "_small"}) {
            award("sequence", "large, then small", 200.0);
        }
    }

    void grab(const bool open) {
        const Pose grasp = outOf(pose, {-0.350735, -0.073819, -0.241335, 0.0, 0.0, 0.0});
        const bool was_open = std::exchange(jaws_open, open);
        opened_again += open && was_open ? 1 : 0;
        const Pose on_table = into(props.at("table"), grasp);
        if (!open) {
            // Closing they reach below the grasp point, and what is there lifts the vehicle: on its way down again it
            // lands on another object.
            if (std::max(std::fabs(on_table[X]), std::fabs(on_table[Y])) < 0.33 && on_table[Z] < 0.038) {
                hits.try_emplace("the tabletop, with the jaws", time);
            }
            for (auto &[name, object] : props) {
                const double off = std::hypot(object[X] - grasp[X], object[Y] - grasp[Y], object[Z] - 0.02 - grasp[Z]);
                if (was_open && name.starts_with("object_") && off < 0.05) {
                    held = name;
                    in_baskets.erase(name);
                    tracks.erase(name);
                }
            }
        } else if (!held.empty()) {
            const std::string object = std::exchange(held, "");
            ++let_go;
            award("drop " + object, "let go", 200.0);
            props.at(object)[Z] = -2.0;  // off the table, sub_vision has nothing to say of it
            for (const auto &[name, basket] : props) {
                const Pose off = into(basket, grasp);
                if (name.starts_with("basket_") && std::fabs(off[X]) < 0.12 && std::fabs(off[Y]) < 0.17) {
                    const bool own = object.substr(7, 6) == name.substr(7, 6);
                    award("basket " + object, name, own ? 700.0 : 500.0);
                    in_baskets.insert(object);
                    turned_since = 0.0;
                    // Where it is still to be seen, and could be taken out again.
                    props.at(object) = {grasp[X], grasp[Y], basket[Z] - 0.1, 0.0, 0.0, 0.0};
                }
            }
        }
    }

    // The run is over: by a breach, with the mission, or when its time is up. What is left of that counts after a row,
    // a marker or torpedo that hit, and surfacing with all of the hull inside.
    void end() {
        const auto surfaced = awards.find("surface");
        const bool earned = points("slalom_") > 0.0 && (filled.size() + shots.size() > 0 || points("marker") > 0.0) &&
                            surfaced != awards.end() && surfaced->second.points > 400.0;
        award("time", "left", earned ? (scenario.run_time - time) / 60.0 * 100.0 : 0.0);
    }

    // As a tracker does that has not seen something for a moment.
    void forget(const std::string &prefix) {
        std::erase_if(tracks, [&](const auto &track) { return track.first.starts_with(prefix); });
    }

    double score() const {
        double total = 0.0;
        for (const auto &[key, given] : awards) {
            total += given.points;
        }
        return total;
    }

    double points(const std::string &prefix) const {
        double total = 0.0;
        for (const auto &[key, given] : awards) {
            total += key.starts_with(prefix) ? given.points : 0.0;
        }
        return total;
    }

    std::string report() const {
        std::vector<std::pair<std::string, Award>> given(awards.begin(), awards.end());
        std::ranges::sort(given, {}, [](const auto &award) { return award.second.time; });
        std::string text;
        for (const auto &[key, award] : given) {
            text += std::to_string(static_cast<int>(award.time)) + " s  " + key + ": " + award.what + ", " +
                    std::to_string(static_cast<int>(award.points)) + "\n";
        }
        for (const auto &[hit, when] : hits) {
            text += "hit " + hit + " after " + std::to_string(static_cast<int>(when)) + " s\n";
        }
        text += breached ? "breached outside the octagon" + (lost_in.empty() ? "" : " during " + lost_in) + "\n" : "";
        return text + std::to_string(static_cast<int>(score())) + " points in " +
               std::to_string(static_cast<int>(time)) + " s\n";
    }

    const Scenario scenario;
    Pose pose{};           // the vehicle's, in truth
    double bearing = 0.0;  // rad; the gate's from its heading at the release, as the crew sees it and types it in
    std::map<std::string, Pose> props, mapped;
    std::map<std::string, Pose> placed;  // as mapped, in odom
    std::map<std::string, Award> awards;
    std::map<std::string, double> hits;     // what it ran into, and when first
    std::map<std::string, double> touched;  // for how long in all, s
    bool caught = false;                    // in a rope, say
    // Where on the hull it is up against something, and how far that turns it from where it should be heading.
    mutable std::array<double, 2> contact{};
    double pushed = 0.0, pushed_until = 0.0;
    std::string role_taken;
    bool breached = false;
    std::string lost_in;  // the task that a breach put an end to; none if it was over and done
    bool dvl = true;
    bool blind = false;                // sub_vision has died
    bool deaf = false;                 // and sub_acoustics hears nothing
    std::set<std::string> overlooked;  // prefixes of what it does not see now
    double time = 0.0;
    double nearest_pole = 100.0;   // on the way home, m from the middle of the vehicle
    int let_go = 0;                // how often the grabber opened with an object in it
    int opened_again = 0;          // and how often it was open already
    std::set<std::string> passed;  // rows, by either gap

   private:
    static Layout find(const Scenario &scenario) {
        Layout found =
            scenario.layout == ACROSS.name ? ACROSS : *std::ranges::find(LAYOUTS, scenario.layout, &Layout::name);
        found.gate = scenario.gate.value_or(found.gate);
        return found;
    }

    static Pose at(const Place &place, const double z) { return {place.x, place.y, z, 0.0, 0.0, place.yaw}; }

    void place() {
        const Pose gate = at(layout.gate, -0.2);
        const auto put = [&](const std::string &name, const Place &where, const double z) {
            props[name] = outOf(gate, at(where, 0.0));
            props[name][Z] = z;
        };
        props["gate"] = gate;
        put("path_1", layout.paths[0], -1.67);
        put("path_2", layout.paths[1], -1.67);
        const Pose slalom = at(layout.slalom, 0.0);
        for (int i = 0; i < 3; ++i) {
            const Pose row = outOf(slalom, {layout.rows[i][0], layout.rows[i][1], 0.0, 0.0, 0.0, 0.0});
            put("slalom_" + std::to_string(i + 1), {row[X], row[Y], row[YAW]}, -1.2);
        }
        const auto on = [&](const Place &base, const std::string &name, const double x, const double y, const double z,
                            const double yaw = 0.0) {
            const Pose local = outOf(at(base, 0.0), {x, y, 0.0, 0.0, 0.0, yaw});
            put(name, {local[X], local[Y], local[YAW]}, z);
        };
        on(layout.bins, "bin_SURVEY_1", -0.228, -0.444, -2.1 + 0.596);
        on(layout.bins, "bin_SURVEY_2", 0.228, 0.464, -2.1 + 0.866);
        on(layout.bins, "bin_SEARCH_1", 0.454, -0.207, -2.1 + 0.629);
        on(layout.bins, "bin_SEARCH_2", -0.454, 0.248, -2.1 + 0.764);
        const double board = -1.223;
        put("torpedo_board", layout.board, board);
        const std::string upper = scenario.swapped ? "SEARCH" : "SURVEY";
        const std::string lower = scenario.swapped ? "SURVEY" : "SEARCH";
        on(layout.board, "opening_" + upper + "_large", 0.0, 0.204, board + 0.055);
        on(layout.board, "opening_" + upper + "_small", 0.0, -0.004, board + 0.186);
        on(layout.board, "opening_" + lower + "_large", 0.0, -0.212, board - 0.214);
        on(layout.board, "opening_" + lower + "_small", 0.0, 0.001, board - 0.194);
        put("octagon", layout.octagon, 0.0);
        const std::array<const char *, 4> pictures = {"SEARCH_2", "SURVEY_2", "SEARCH_1", "SURVEY_1"};
        for (int i = 0; i < 4; ++i) {
            const double angle = i * M_PI_2;
            on(layout.octagon, std::string("image_") + pictures[i], 1.386 * std::cos(angle), 1.386 * std::sin(angle),
               -0.209, angle);
        }
        const double top = -1.355;
        put("table", layout.octagon, top);
        on(layout.octagon, "basket_SURVEY", 0.456, 0.0, top + 0.1);
        on(layout.octagon, "basket_SEARCH", -0.456, 0.0, top + 0.1);
        on(layout.octagon, "object_SURVEY_1", -0.14, 0.07, top + 0.05);
        on(layout.octagon, "object_SURVEY_2", 0.22, 0.13, top + 0.03);
        on(layout.octagon, "object_SEARCH_1", 0.13, -0.12, top + 0.05);
        on(layout.octagon, "object_SEARCH_2", -0.08, -0.18, top + 0.03);
        if (scenario.next_gate) {
            props["next_gate"] = outOf(gate, {4.0, -11.0, 0.0, 0.0, 0.0, 0.0});
        }
    }

    // Of all that is there a course map has these, each `map_error` off.
    void drawMap() {
        for (const auto &[name, where] : props) {
            for (const char *kind : {"gate", "path_", "slalom_", "bin_", "torpedo_board", "octagon", "table"}) {
                if (scenario.map_error >= 0.0 && name.starts_with(kind)) {
                    const double angle = 2.3 * static_cast<double>(name.size()) + static_cast<double>(name.back());
                    mapped[name] = where;
                    mapped[name][X] += scenario.map_error * std::cos(angle);
                    mapped[name][Y] += scenario.map_error * std::sin(angle);
                }
            }
        }
    }

    void move_props() {
        for (const std::vector<std::string> &together : {std::vector<std::string>{"path_1"},
                                                         {"path_2"},
                                                         {"slalom_"},
                                                         {"bin_"},
                                                         {"torpedo_board", "opening_"},
                                                         {"octagon", "image_", "table", "basket_", "object_"},
                                                         {"gate"}}) {
            const Pose from = props.lower_bound(together.front())->second;
            Pose by = {from[X] + within(scenario.moved), from[Y] + within(scenario.moved)};
            by[YAW] = within(scenario.moved_yaw);
            by[Z] = together.front() == "octagon" ? 0.0 : within(scenario.moved_up);
            for (auto &[name, prop] : props) {
                if (std::ranges::any_of(together,
                                        [&, &name = name](const auto &part) { return name.starts_with(part); })) {
                    prop = outOf(by, into({from[X], from[Y], 0.0, 0.0, 0.0, 0.0}, prop));
                }
            }
        }
    }

    // sub_control

    // The estimate's errors are the vehicle's own: what it is told to go to is off by them, and so is what it sees.
    Pose toTruth(const Pose &odom) const { return outOf(pose, into(estimate, odom)); }

    Pose toOdom(const Pose &truth) const {
        Pose odom = outOf(estimate, into(pose, truth));
        odom[YAW] = normalizeAngle(odom[YAW]);
        return odom;
    }

    // What the DVL and the gyro make of the way since the last time.
    void reckon() {
        const Errors &errors = scenario.errors;
        const Pose step = into(std::exchange(reckoned, pose), pose);
        const double c = (1.0 + errors.dvl_scale) * std::cos(errors.dvl_turn);
        const double s = (1.0 + errors.dvl_scale) * std::sin(errors.dvl_turn);
        const double turn = (1.0 + errors.gyro_scale) * normalizeAngle(step[YAW]) + errors.gyro_drift * DT;
        estimate = outOf(estimate, {c * step[X] - s * step[Y], s * step[X] + c * step[Y], step[Z], 0.0, 0.0, turn});
        const double way = (measured() ? scenario.drift : 0.08) * std::hypot(step[X], step[Y]);
        estimate[X] += 0.6 * way;
        estimate[Y] += 0.8 * way;
    }

    void obey(const SetpointMsg &msg) {
        taken_up = msg.id;
        const double speed = msg.speed > 0.0 ? msg.speed : 1.0;
        for (std::size_t axis = 0; axis < 6; ++axis) {
            if (msg.mode[axis] == SetpointMsg::KEEP) {
                continue;
            }
            mode[axis] = msg.mode[axis];
            limit[axis] = msg.mode[axis] == SetpointMsg::POSITION ? speed : 1.0;
            streamed[axis] = msg.velocity[axis];
            if (msg.mode[axis] == SetpointMsg::POSITION) {
                targets_odom[axis] = msg.position[axis];
            }
        }
        if (msg.mode[Z] != SetpointMsg::KEEP) {
            surfacing = msg.surfacing;
        }
        stream_ends = time + (msg.timeout > 0.0 ? msg.timeout : 1e9);
    }

    void move() {
        for (std::size_t axis = 0; axis < 6; ++axis) {
            if (mode[axis] == SetpointMsg::VELOCITY && time > stream_ends) {
                mode[axis] = SetpointMsg::HOLD;
            }
        }
        const Pose target = toTruth(targets_odom);
        const double faster = scenario.speed / 0.55;
        const auto towards = [](const double off, const double top) { return std::clamp(1.2 * off, -top, top); };
        const auto change = [](double &v, const double wanted, const double by) {
            v += std::clamp(wanted - v, -by, by);
        };

        std::array<double, 2> wanted{};
        if (mode[X] == SetpointMsg::POSITION) {
            const double dx = target[X] - pose[X];
            const double dy = target[Y] - pose[Y];
            const double distance = std::hypot(dx, dy);
            const double speed = towards(distance, 0.55 * faster * limit[X]);
            wanted = {distance > 0 ? speed * dx / distance : 0.0, distance > 0 ? speed * dy / distance : 0.0};
        } else if (mode[X] == SetpointMsg::VELOCITY) {
            const double c = std::cos(pose[YAW]);
            const double s = std::sin(pose[YAW]);
            wanted = {c * streamed[X] - s * streamed[Y], s * streamed[X] + c * streamed[Y]};
        }
        change(v[X], wanted[0], 0.3 * faster * DT);
        change(v[Y], wanted[1], 0.3 * faster * DT);

        const double ceiling = surfacing ? AFLOAT : -0.5;
        const double z = mode[Z] == SetpointMsg::POSITION
                             ? towards(std::min(target[Z], ceiling) - pose[Z], 0.3 * faster * limit[Z])
                         : mode[Z] == SetpointMsg::VELOCITY ? streamed[Z]
                         : mode[Z] == SetpointMsg::EFFORT   ? 0.1  // it floats
                                                            : 0.0;
        change(v[Z], z, 0.3 * faster * DT);
        const double turn = mode[YAW] == SetpointMsg::POSITION
                                ? towards(normalizeAngle(target[YAW] + pushed - pose[YAW]), faster * limit[YAW])
                            : mode[YAW] == SetpointMsg::VELOCITY ? std::clamp(streamed[YAW], -faster, faster)
                                                                 : 0.0;
        change(v[YAW], turn, 1.0 * faster * DT);

        // A held axis stays where it came to rest.
        for (const std::size_t axis : {X, Y, Z, YAW}) {
            const double speed = axis <= Y ? std::hypot(v[X], v[Y]) : std::fabs(v[axis]);
            if (mode[axis] == SetpointMsg::HOLD && speed < 0.02) {
                targets_odom[axis] = estimate[axis];
                mode[axis] = SetpointMsg::POSITION;
            }
        }

        const Pose before = pose;
        for (const std::size_t axis : {X, Y, Z, YAW}) {
            pose[axis] += v[axis] * DT;
        }
        if (caught) {
            pose[X] = before[X];
            pose[Y] = before[Y];
            v[X] = v[Y] = 0.0;
        }
        pose[Z] = std::min(pose[Z], AFLOAT);
        pose[YAW] = normalizeAngle(pose[YAW]);
        from_start += std::hypot(estimate[X], estimate[Y]) * DT;
        if (const std::string hit = collision(); !hit.empty()) {
            hits.try_emplace(hit, time);
            touched[hit] += DT;
            pushed = 0.0;
            pushed_until = time + 0.3;
            if (!pivot(before, wanted, target[YAW])) {
                giveWay(before);
            }
        } else if (time > pushed_until) {
            pushed = 0.0;
        }
        reckon();
    }

    // What stands upright gets caught in the frame of the hull: held back beside its middle the vehicle swings around
    // it, by up to 1 rad in the full simulator. False if it is held in its middle, or cannot.
    bool pivot(const Pose &before, const std::array<double, 2> &wanted, const double heading) {
        const double push = std::hypot(wanted[0], wanted[1]);
        if (push < 0.05) {
            return false;
        }
        const Pose pole = outOf(pose, {contact[0], contact[1], 0.0, 0.0, 0.0, 0.0});
        const Pose held = into(before, pole);
        const double c = std::cos(before[YAW]) / push, s = std::sin(before[YAW]) / push;
        const double ahead = c * wanted[0] + s * wanted[1], left = c * wanted[1] - s * wanted[0];
        if (ahead * held[X] + left * held[Y] < 0.1) {
            return false;  // it is going away from that
        }
        const double beside = ahead * held[Y] - left * held[X];
        if (std::fabs(beside) < 0.03) {
            return false;
        }
        pushed = 0.9 * std::clamp(beside / 0.25, -1.0, 1.0);
        const Pose wants = pose;
        pose = before;
        pose[Z] = wants[Z];
        pose[YAW] += std::clamp(normalizeAngle(heading + pushed - pose[YAW]), -0.4 * DT, 0.4 * DT);
        const Pose there = outOf({0.0, 0.0, 0.0, 0.0, 0.0, pose[YAW]}, {held[X], held[Y], 0.0, 0.0, 0.0, 0.0});
        pose[X] = pole[X] - there[X];
        pose[Y] = pole[Y] - there[Y];
        if (!collision().empty()) {
            pose = wants;
            return false;
        }
        v[X] = 0.1 * wanted[0] / push;
        v[Y] = 0.1 * wanted[1] / push;
        v[YAW] = 0.0;
        return true;
    }

    // Up against something the vehicle only goes on the ways that are free: it may still turn, dive or move sideways.
    void giveWay(const Pose &before) {
        using Ways = std::vector<std::size_t>;
        const Pose wanted = pose;
        for (const Ways &blocked :
             {Ways{YAW}, Ways{Z}, Ways{X, Y}, Ways{Z, YAW}, Ways{X, Y, YAW}, Ways{X, Y, Z}, Ways{X, Y, Z, YAW}}) {
            pose = wanted;
            for (const std::size_t axis : blocked) {
                pose[axis] = before[axis];
            }
            if (collision().empty()) {
                break;
            }
        }
        for (const std::size_t axis : {X, Y, Z, YAW}) {
            v[axis] = pose[axis] == wanted[axis] ? v[axis] : 0.0;
        }
    }

    // What the hull is up against: poles, the gate's legs, the board. It passes under the gate's divider and pictures.
    std::string collision() const {
        const auto touches = [&](const double x, const double y, const double radius) {
            const Pose at = into(pose, {x, y, 0.0, 0.0, 0.0, 0.0});
            const double dx = std::max({-HULL_REAR - at[X], 0.0, at[X] - HULL_FRONT});
            const double dy = std::max(std::fabs(at[Y]) - HULL_SIDE, 0.0);
            if (std::hypot(dx, dy) >= radius) {
                return false;
            }
            contact = {at[X], at[Y]};
            return true;
        };
        const double top = pose[Z] + HULL_TOP;
        const double bottom = pose[Z] - HULL_BOTTOM;
        for (int i = 1; i <= 3; ++i) {
            const std::string row = "slalom_" + std::to_string(i);
            for (const double y : {-1.524, 0.0, 1.524}) {
                const Pose pole = outOf(props.at(row), {0.0, y, 0.0, 0.0, 0.0, 0.0});
                if (touches(pole[X], pole[Y], 0.017) && bottom < pole[Z] + 0.45 && top > pole[Z] - 0.45) {
                    return row;
                }
            }
        }
        for (const double y : {-1.475, 1.475}) {
            const Pose leg = outOf(props.at("gate"), {0.0, y, 0.0, 0.0, 0.0, 0.0});
            if (touches(leg[X], leg[Y], 0.045) && bottom < -0.2) {
                return "the gate's leg";
            }
        }
        const Pose divider = props.at("gate");
        if (touches(divider[X], divider[Y], 0.025) && top > divider[Z] - 0.63) {
            return "the gate's divider";
        }
        for (double y = -0.3; y <= 0.31; y += 0.1) {
            const Pose board = outOf(props.at("torpedo_board"), {0.0, y, 0.0, 0.0, 0.0, 0.0});
            if (touches(board[X], board[Y], 0.01) && top > board[Z] - 0.3 && bottom < board[Z] + 0.3) {
                return "the board";
            }
        }
        for (const auto &[towards, away] : scenario.walls) {
            for (const auto &[x, y] : {std::pair{HULL_FRONT, HULL_SIDE},
                                       {HULL_FRONT, -HULL_SIDE},
                                       {-HULL_REAR, HULL_SIDE},
                                       {-HULL_REAR, -HULL_SIDE}}) {
                const Pose corner = into(at(layout.gate, 0.0), outOf(pose, {x, y, 0.0, 0.0, 0.0, 0.0}));
                if (corner[X] * std::cos(towards) + corner[Y] * std::sin(towards) > away) {
                    contact = {x, y};
                    return "the wall";
                }
            }
        }
        const Pose post = outOf(props.at("torpedo_board"), {-0.3, -0.55, 0.0, 0.0, 0.0, 0.0});
        if (touches(post[X], post[Y], 0.04) && bottom < -1.45) {
            return "the pinger's post";
        }
        for (const auto &[name, prop] : props) {
            if (name.starts_with("image_") && touches(prop[X], prop[Y], 0.1) && top > -0.36) {
                return "a picture of the octagon";
            }
            if (name.starts_with("bin_") && touches(prop[X], prop[Y], 0.17) && bottom < prop[Z]) {
                return "a crate";
            }
            if (name == "table" && touches(prop[X], prop[Y], 0.36)) {
                // Or the open jaws land on them first.
                const auto on_them = [&](const double side) {
                    const Pose jaw = into(prop, outOf(pose, {-0.35, -0.074 + side, 0.0, 0.0, 0.0, 0.0}));
                    return std::fabs(jaw[X]) > 0.31 || std::fabs(jaw[Y]) > 0.345;
                };
                const double lowest = jaws_open && (on_them(0.14) || on_them(-0.14)) ? 0.191 : FRAME_BOTTOM;
                if (pose[Z] - lowest < prop[Z] + 0.11) {
                    return "the pipes around the table";
                }
            }
        }
        return "";
    }

    // Sensors

    // Where the DVL's beams graze the walls, and it loses the bottom.
    bool amongCrates() const {
        for (const auto &[name, prop] : props) {
            const Pose off = into(prop, pose);
            if (name.starts_with("bin_") && pose[Z] < -0.8 && std::hypot(off[X], off[Y]) < 0.6) {
                return true;
            }
        }
        return false;
    }

    bool measured() const { return dvl && time >= bottom_lost && !amongCrates(); }

    void sense() {
        const Pose &odom = estimate;
        nav_msgs::msg::Odometry odometry;
        odometry.child_frame_id = "marlin_v3/base_link";
        odometry.pose.pose.position.x = odom[X];
        odometry.pose.pose.position.y = odom[Y];
        odometry.pose.pose.position.z = odom[Z];
        odometry.pose.pose.orientation.z = std::sin(odom[YAW] / 2.0);
        odometry.pose.pose.orientation.w = std::cos(odom[YAW] / 2.0);
        const double c = std::cos(pose[YAW]);
        const double s = std::sin(pose[YAW]);
        odometry.twist.twist.linear.x = c * v[X] + s * v[Y];
        odometry.twist.twist.linear.y = -s * v[X] + c * v[Y];
        odometry.twist.twist.linear.z = v[Z];
        odometry.twist.twist.angular.z = v[YAW];
        node->vehicle.onOdometry(odometry);

        Vehicle::ErrorMsg error;
        error.command_id = taken_up;
        for (std::size_t axis = 0; axis < 6; ++axis) {
            error.mode[axis] = mode[axis];
        }
        error.xy_measured = measured();
        error.z_measured = true;
        for (const std::size_t axis : {X, Y, Z}) {
            error.pos_error[axis] = mode[axis] == SetpointMsg::POSITION ? targets_odom[axis] - odom[axis] : 0.0;
        }
        error.att_error[2] = mode[YAW] == SetpointMsg::POSITION ? normalizeAngle(targets_odom[YAW] - odom[YAW]) : 0.0;
        node->vehicle.onError(error);
    }

    struct Track {
        unsigned times_seen = 0;
        Pose odom{};
        double sigma = 0.5;
        unsigned id = 0;
        double last = 0.0;    // s, when it was seen
        double unseen = 0.0;  // of the time that takes to lose it, how much it was in view and not recognized
        bool lost = false;    // and then sub_vision takes it to be gone
    };

    bool visible(const std::string &name) const {
        const auto it = [&](const std::string &prefix) { return name.starts_with(prefix); };
        return std::ranges::none_of(scenario.unseen, it) && std::ranges::none_of(overlooked, it);
    }

    bool chance(const double of) { return of >= 1.0 || std::uniform_real_distribution()(random) < of; }

    double within(const double limit) { return std::uniform_real_distribution(-limit, limit)(random); }

    // In this look.
    bool recognized(const std::string &name) {
        double recall = 1.0;
        // The longer of two that begin the same way comes later.
        for (const auto &[prefix, chance] : scenario.recall) {
            recall = name.starts_with(prefix) ? chance : recall;
        }
        const bool found = visible(name) && chance(recall);
        // Of the gate there is hardly ever all in the picture, and only then it would have to be found.
        if (const auto track = tracks.find(name); !found && track != tracks.end() && name != "gate") {
            const double patience = expected(name, track->second) ? PATIENCE : LOST_AFTER;
            track->second.unseen = std::min(1.0, track->second.unseen + LOOK * DT / patience);
            track->second.lost = track->second.lost || track->second.unseen >= 1.0;
        }
        return found;
    }

    // Whether the course map has it, or what it is on, about where it is seen.
    bool expected(const std::string &name, const Track &track) const {
        const auto is = [&](const char *kind) { return name.starts_with(kind); };
        const bool on_table = is("object_") || is("basket_");
        const auto place = placed.find(is("image_")     ? "octagon"
                                       : is("opening_") ? "torpedo_board"
                                       : on_table       ? "table"
                                                        : name);
        const double around = is("image_") ? 1.4 : on_table ? 0.6 : 0.0;
        return place != placed.end() &&
               std::hypot(track.odom[X] - place->second[X], track.odom[Y] - place->second[Y]) < 1.5 + around;
    }

    bool known(const std::string &name) const {
        const auto track = tracks.find(name);
        return track != tracks.end() && track->second.times_seen >= CONFIRMED && !track->second.lost;
    }

    // From two crates on it is clear which is which.
    bool toldApart() const {
        return std::ranges::count_if(tracks, [](const auto &entry) {
                   return entry.first.starts_with("bin_") && entry.second.times_seen > 1 && !entry.second.lost;
               }) > 1;
    }

    // What vision calls it. Called so, that one is the first again.
    std::string called(const std::string &name) const {
        if (!scenario.misnamed || !name.starts_with("bin_") || toldApart()) {
            return name;
        }
        return name.substr(0, name.size() - 1) + (name.ends_with('1') ? "2" : "1");
    }

    // Distance, if a point is in the front camera's view.
    std::optional<double> ahead(const Pose &point) const {
        const Pose at = into(pose, point);
        const double x = at[X] - 0.33;
        const double z = at[Z] - 0.166;
        const double distance = std::hypot(x, at[Y], z);
        const bool in_view = x > 0.3 && std::fabs(at[Y]) < x * std::tan(0.614) && std::fabs(z) < x * std::tan(0.377);
        return in_view ? std::optional(distance) : std::nullopt;
    }

    std::optional<double> below(const Pose &point) const {
        const Pose at = into(pose, point);
        const double depth = -(at[Z] + 0.12);
        const bool in_view = depth > 0.15 && std::fabs(at[X] + 0.22841) < depth * std::tan(0.5) - 0.05 &&
                             std::fabs(at[Y] - 0.078914) < depth * std::tan(0.6) - 0.05;
        return in_view ? std::optional(depth) : std::nullopt;
    }

    // Where the cameras have a point, being turned on their mounts, not as long as they say, and late.
    Pose pictured(const Pose &truth) const {
        const auto &[roll, pitch, yaw] = scenario.errors.cameras;
        const Pose at = into(pose, truth);
        const double longer = 1.0 + scenario.errors.focal;
        const double turned = yaw + scenario.errors.late * v[YAW];
        Pose there = outOf(
            pose, {longer * (at[X] - turned * at[Y] + pitch * at[Z]), longer * (at[Y] + turned * at[X] - roll * at[Z]),
                   longer * (at[Z] + roll * at[Y] - pitch * at[X]), 0.0, 0.0, at[YAW] + turned});
        there[X] += scenario.errors.late * v[X];
        there[Y] += scenario.errors.late * v[Y];
        return there;
    }

    void sight(const std::string &name, const double distance, const double relative = 0.02,
               const double turned = 0.0) {
        if (recognized(name)) {
            measure(name, distance, relative, turned);
        }
    }

    void measure(const std::string &name, const double distance, const double relative = 0.02,
                 const double turned = 0.0) {
        const bool misplaced = name == scenario.mistaken && !sorted_out;
        Pose there = pictured(props.at(name == "gate" && gate_is_next ? "next_gate"
                                       : misplaced                    ? "bin_SEARCH_2"
                                                                      : name));
        Track &track = tracks[name];
        ++track.times_seen;
        track.last = time;
        track.unseen = std::max(0.0, track.unseen - 3.0 * LOOK * DT / LOST_AFTER);
        track.lost = track.lost && track.unseen > 0.0;
        track.id = track.id != 0 ? track.id : ++last_id;
        // Off by a constant part of the distance, plus a little noise, which the track averages out.
        const double angle = 1.7 * static_cast<double>(name.size()) + track.id;
        there[X] += relative * distance * std::cos(angle) + noise();
        there[Y] += relative * distance * std::sin(angle) + noise();
        there[Z] += 0.3 * relative * distance + noise() + (name.starts_with("object_") ? scenario.too_high : 0.0);
        there[YAW] += turned + 0.02 * std::sin(angle);
        const Pose measured = toOdom(there);
        const double weight = std::max(0.1, 1.0 / track.times_seen);
        for (const std::size_t axis : {X, Y, Z}) {
            track.odom[axis] += weight * (measured[axis] - track.odom[axis]);
        }
        track.odom[YAW] += weight * normalizeAngle(measured[YAW] - track.odom[YAW]);
        track.sigma = 0.01 + relative * distance;
    }

    // From one picture alone nobody knows how far to the side of it the middle is.
    void sightOctagon() {
        if (std::exchange(octagon_is_next, false)) {
            tracks.erase("octagon");
        }
        const auto known = std::ranges::count_if(tracks, [](const auto &track) {
            return track.first.starts_with("image_") && track.second.times_seen >= CONFIRMED;
        });
        Track &track = tracks["octagon"];
        ++track.times_seen;
        track.last = time;
        track.id = track.id != 0 ? track.id : ++last_id;
        const bool sure = known > 1 || tracks.contains("table");
        Pose there = pictured(props.at("octagon"));
        there[X] += sure ? 0.05 : 0.3;
        there[Y] -= sure ? 0.05 : 0.3;
        track.odom = toOdom(there);
        track.sigma = sure ? 0.1 : 0.6;
    }

    double noise() { return 0.004 * normal(random); }

    void look() {
        if (!blind) {
            lookAhead();
            lookBelow();
        }
        std::vector<Prop> message;
        std::erase_if(ghosts, [this](const auto &ghost) {
            const Pose off = into(pose, ghost.second);
            return std::hypot(off[X] - 0.7, off[Y]) < 1.4 || known(ghost.first);  // looked at, or better known
        });
        for (const auto &[name, there] : ghosts) {
            const Pose odom = toOdom(there);
            message.push_back(makeProp(name, odom[X], odom[Y], odom[Z], odom[YAW], 10, 1000));
        }
        // What was not confirmed in time is forgotten.
        std::erase_if(tracks, [this](const auto &entry) {
            return entry.second.times_seen < CONFIRMED && (entry.second.lost || time - entry.second.last > 15.0);
        });
        int rows = 0;
        for (const auto &[name, track] : tracks) {
            if (!known(name)) {
                continue;
            }
            // Without a map the rows are numbered as they are met, those that were seen.
            const bool row = name.starts_with("slalom_") && scenario.map_error < 0.0;
            Prop prop = makeProp(row ? "slalom_" + std::to_string(++rows) : called(name), track.odom[X], track.odom[Y],
                                 track.odom[Z], track.odom[YAW], track.times_seen, track.id);
            if (name.starts_with("bin_") && toldApart()) {
                addLabel(prop, "which", "known");
            }
            prop.pose.covariance[0] = prop.pose.covariance[7] = track.sigma * track.sigma;
            if (name == "gate" && panels_read >= VOTES) {
                addLabel(prop, "left_panel", scenario.swapped ? "SEARCH" : "SURVEY");
                addLabel(prop, "right_panel", scenario.swapped ? "SURVEY" : "SEARCH");
            }
            message.push_back(prop);
        }
        // What may be a crate, as long as none is known.
        const std::pair<const std::string, Track> *maybe = nullptr;
        for (const auto &entry : tracks) {
            const Track &track = entry.second;
            if (entry.first.starts_with("bin_") && track.times_seen > 0 &&
                (maybe == nullptr ||
                 std::pair(track.times_seen, track.last) > std::pair(maybe->second.times_seen, maybe->second.last))) {
                maybe = &entry;
            }
        }
        if (maybe != nullptr && !known(maybe->first)) {
            const Track &track = maybe->second;
            message.push_back(makeProp("maybe_bin", track.odom[X], track.odom[Y], track.odom[Z], track.odom[YAW],
                                       track.times_seen, track.id));
        }
        layMap(message);
        if (!blind) {
            MissionNode::PropArray array;
            array.props = message;
            node->props_callback(node->vision, array);
        }
        if (!scenario.pinger.empty() && !deaf) {
            MissionNode::PropArray heard;
            const Pose by = toOdom(props.at(scenario.pinger));
            // Its bearings tell which task it is at long before where it is.
            heard.props = {makeProp("pinger", by[X] - 4.0, by[Y] + 3.0, -2.1, 0.0, 3)};
            addLabel(heard.props[0], "at", scenario.pinger);
            node->props_callback(node->acoustics, heard);
        }
    }

    // The map's props that were not seen, as sub_vision places them: turned and shifted to fit those that were best.
    // Until the gate is seen itself, the start and the bearing typed in are one of those.
    void layMap(std::vector<Prop> &message) {
        constexpr double YAW_SIGMA = 0.15;  // rad; of the map's yaws, and of a vehicle that was pointed by hand
        if (mapped.empty() || !(known("gate") || scenario.heading_known)) {
            return;  // nothing to place, or nowhere
        }
        struct Anchor {
            Pose map, odom;
            double weight, yaw_weight;
        };
        std::vector<Anchor> anchors;
        const auto fit = [&](const Pose &map, const Pose &odom, const double sigma, const double yaw_sigma) {
            anchors.push_back({map, odom, 1.0 / (sigma * sigma), 1.0 / (yaw_sigma * yaw_sigma)});
        };
        for (const auto &[name, map] : mapped) {
            if (known(called(name))) {
                const Track &track = tracks.at(called(name));
                fit(map, track.odom, std::hypot(name == "gate" ? 0.0 : scenario.map_sigma, track.sigma), YAW_SIGMA);
            }
        }
        if (!known("gate")) {
            // Where that was becomes less sure, as in sub_vision's drift.py: by the gyro, the DVL and what comes and
            // goes.
            const double drifted =
                std::hypot(1.7e-4 * from_start, 0.012 * std::hypot(estimate[X], estimate[Y]), 0.015 * std::sqrt(time));
            fit({0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0, 0.0, bearing},
                std::hypot(scenario.map_sigma, drifted), YAW_SIGMA);
        }

        double weight = 0.0;
        Pose there{}, here{};  // the anchors' middle, on the map and in odom
        for (const Anchor &one : anchors) {
            weight += one.weight;
            for (const std::size_t axis : {X, Y}) {
                there[axis] += one.weight * one.map[axis];
                here[axis] += one.weight * one.odom[axis];
            }
        }
        for (const std::size_t axis : {X, Y}) {
            there[axis] /= weight;
            here[axis] /= weight;
        }
        double along = 0.0, across = 0.0, stiff = 0.0;
        for (const Anchor &one : anchors) {
            const Pose from = into(there, one.map), to = into(here, one.odom);
            const double turn = one.odom[YAW] - one.map[YAW];
            along += one.weight * (from[X] * to[X] + from[Y] * to[Y]) + one.yaw_weight * std::cos(turn);
            across += one.weight * (from[X] * to[Y] - from[Y] * to[X]) + one.yaw_weight * std::sin(turn);
            stiff += one.weight * (from[X] * from[X] + from[Y] * from[Y]) + one.yaw_weight;
        }
        here[YAW] = std::atan2(across, along);
        // What was seen further from its place than the map admits to says the same of all the rest.
        double misses = 0.0;
        int seen = 0;
        for (const auto &[name, map] : mapped) {
            if (known(called(name)) && name != "gate") {
                const Pose off = into(outOf(here, into(there, map)), tracks.at(called(name)).odom);
                misses += (off[X] * off[X] + off[Y] * off[Y]) / (scenario.map_sigma * scenario.map_sigma);
                ++seen;
            }
        }
        const double worse = std::max(1.0, misses / std::max(1, seen));
        // The crates hang on one frame: one that is seen tells where the others are.
        const std::string *crate = nullptr;
        for (const auto &[name, map] : mapped) {
            if (name.starts_with("bin_") && known(name) &&
                (crate == nullptr || tracks.at(name).sigma < tracks.at(*crate).sigma)) {
                crate = &name;
            }
        }
        for (const auto &[name, map] : mapped) {
            const Pose from = into(there, map);
            Pose odom = placed[name] = outOf(here, from);
            if (!known(called(name))) {
                double variance = worse * (scenario.map_sigma * scenario.map_sigma + 1.0 / weight);
                Point around{here[Y] - odom[Y], odom[X] - here[X]};  // where a turn of the map would shift it, m/rad
                if (crate != nullptr && name.starts_with("bin_")) {
                    const Track &seen = tracks.at(*crate);
                    odom = outOf(seen.odom, into(mapped.at(called(*crate)), map));
                    variance = seen.sigma * seen.sigma + 0.1 * 0.1;
                    around = {0.0, 0.0};
                }
                Prop prop = makeProp(name, odom[X], odom[Y], odom[Z], odom[YAW], 0);
                auto &covariance = prop.pose.covariance;
                covariance[0] = variance + worse * around.x * around.x / stiff;
                covariance[7] = variance + worse * around.y * around.y / stiff;
                covariance[1] = covariance[6] = worse * around.x * around.y / stiff;
                message.push_back(prop);
            }
        }
    }

    void lookAhead() {
        Pose gate = props.at("gate");
        gate[Z] -= 0.5;
        const auto gate_at = ahead(gate);
        if (gate_at && *gate_at < scenario.clarity * scenario.gate_range && (!scenario.next_gate || *gate_at < 1.8)) {
            if (recognized("gate")) {
                if (std::exchange(gate_is_next, false)) {
                    tracks.erase("gate");
                }
                measure("gate", *gate_at);
            }
            // The back is blank.
            const bool legible = scenario.panels && *gate_at < 4.5 && into(props.at("gate"), pose)[X] < 0.0;
            panels_read += legible && recognized("panel") ? 1 : 0;
        } else if (scenario.next_gate) {
            Pose next = props.at("next_gate");
            next[Z] -= 0.5;
            const auto next_at = ahead(next);
            const bool ours = tracks.contains("gate") && !gate_is_next;
            if (next_at && *next_at < 16.0 && !ours) {
                gate_is_next = true;
                sight("gate", *next_at);
            }
        }
        for (const auto &[name, there] : props) {
            const auto distance = ahead(there);
            if (!distance) {
                continue;
            }
            const double facing =
                std::cos(normalizeAngle(std::atan2(there[Y] - pose[Y], there[X] - pose[X]) - there[YAW]));
            if (name.starts_with("slalom_") && *distance < scenario.clarity * 5.5) {
                sight(name, *distance);
            } else if (name.starts_with("path_") && *distance < scenario.clarity * 4.0) {
                sight(name, *distance, 0.02, 0.25);  // from so flat an angle nobody can tell its direction
            } else if (name == "torpedo_board" && facing > 0.4 && *distance < scenario.clarity * 7.0) {
                // Its openings tell where it is as well, and the pictures beside them whose they are.
                std::vector<std::string> openings;
                for (const char *of : {"SURVEY_large", "SURVEY_small", "SEARCH_large", "SEARCH_small"}) {
                    const std::string opening = std::string("opening_") + of;
                    if (*distance < 3.0 && facing > 0.7 && recognized(opening)) {
                        openings.push_back(opening);
                    }
                }
                prints_read += scenario.board_read && !openings.empty() && recognized("print") ? 1 : 0;
                if (recognized(name) || !openings.empty()) {
                    measure(name, *distance);
                }
                for (const std::string &opening : openings) {
                    if (prints_read >= VOTES) {
                        measure(opening, *distance, 0.008);
                    }
                }
            } else if (name.starts_with("image_") && facing > 0.4 && *distance < scenario.clarity * 6.0 &&
                       recognized(name)) {
                measure(name, *distance);
                if (visible("octagon")) {
                    sightOctagon();
                }
            }
        }
    }

    void lookBelow() {
        const Pose mixed_up = props.at("bin_SEARCH_2");
        if (!sorted_out && std::hypot(mixed_up[X] - pose[X], mixed_up[Y] - pose[Y]) < 0.5) {
            sorted_out = true;
            tracks.erase(scenario.mistaken);
        }
        std::set<std::string> crates;
        double lowest = 0.0;
        for (const auto &[name, there] : props) {
            Pose picture = there;
            picture[Z] -= name.starts_with("bin_") ? 0.26 : 0.0;
            const auto depth = below(picture);
            if (!depth) {
                continue;
            }
            const bool there_to_see = name.starts_with("path_") || name.starts_with("basket_") || name == "table" ||
                                      name.starts_with("bin_") ||
                                      (name.starts_with("object_") && name != held && there[Z] > -1.9);
            if (!there_to_see || !recognized(name)) {
                continue;
            }
            measure(name, *depth);
            if (name == "table" && visible("octagon")) {
                sightOctagon();  // which stands over it
            } else if (name.starts_with("bin_")) {
                crates.insert(name);
                lowest = *depth;
            }
        }
        // Two crates give away the others.
        for (const char *name : {"bin_SURVEY_1", "bin_SURVEY_2", "bin_SEARCH_1", "bin_SEARCH_2"}) {
            if (crates.size() >= 2 && !crates.contains(name) && visible(name)) {
                measure(name, lowest, 0.05);
            }
        }
    }

    // The referee

    void award(const std::string &key, const std::string &what, const double points) {
        if (role_taken.empty()) {
            return;  // nothing scores before the gate
        }
        const auto had = awards.find(key);
        if (had == awards.end() || had->second.points < points) {
            awards[key] = {what, points, time};
        }
        // A random pinger: what it is by has to score first, and then the other.
        const std::string by = key.starts_with("torpedo") ? "torpedo_board" : key == "surface" ? "octagon" : "";
        if (scenario.pinger.empty() || by.empty() || points <= 0.0 || pinger_missed) {
            return;
        }
        if (awards.contains("pinger, first")) {
            if (by != scenario.pinger) {
                awards.try_emplace("pinger, second", Award{by, 1500.0, time});
            }
        } else if (by == scenario.pinger) {
            awards["pinger, first"] = {by, 500.0, time};
        } else {
            pinger_missed = true;
        }
    }

    void judge(const Pose &before) {
        const bool under = pose[Z] + HULL_TOP < 0.0;
        const Pose gate_before = into(props.at("gate"), before);
        const Pose gate = into(props.at("gate"), pose);
        const bool between = std::fabs(gate[Y]) < 1.43 && gate[Z] < 0.0;
        const double from_gate = std::hypot(gate[X], std::max(std::fabs(gate[Y]) - 1.43, 0.0));
        const double turn = normalizeAngle(pose[YAW] - before[YAW]);
        submerged = submerged || under;

        // Turning towards the gate is no style.
        faced = faced || (under && std::cos(gate[YAW]) > 0.7);
        if (from_gate < 3.0 && faced) {
            style.turn(turn);
        } else {
            style = {};
        }
        if (!role_taken.empty()) {
            award("style", "yaw", 100.0 * std::min(8, style.count));
        }
        if (gate_before[X] < 0.0 && gate[X] >= 0.0 && between && role_taken.empty()) {
            const bool left = gate[Y] > 0.0;
            role_taken = left == scenario.swapped ? "SEARCH" : "SURVEY";
            left_lane = left;
            award("gate", left ? "left lane" : "right lane", 100.0);
            award("control", hits.empty() ? "clean" : "touched", hits.empty() ? 150.0 : 0.0);
            award("role", role_taken, role_taken == scenario.role ? 150.0 : 0.0);
            if (scenario.turned != 0.0) {
                award("coin flip", "", 300.0);
            }
            award("style", "yaw", 100.0 * std::min(8, style.count));
        }
        if (role_taken.empty()) {
            checkBreach(under, false);
            return;
        }
        away = away || from_gate > 3.0;
        if (gate_before[X] >= 0.0 && gate[X] < 0.0 && between && away && under) {
            award("home", "", 300.0);
        }

        for (int i = 1; i <= 3; ++i) {
            const std::string row = "slalom_" + std::to_string(i);
            const Pose was = into(props.at(row), before);
            const Pose now = into(props.at(row), pose);
            if (was[X] < 0.0 && now[X] >= 0.0 && std::fabs(now[Y]) < 1.524) {
                passed.insert(row);
                const bool right = (now[Y] > 0.0) == left_lane;
                award(row, right ? "the right side" : "the wrong side", right ? 400.0 : 200.0);
                award(row + " depth", "", 200.0);
            }
            // On the way home; right behind the gate there may be no more room than that.
            if (awards.contains("surface") && gate[X] > 3.0) {
                for (const double y : {-1.524, 0.0, 1.524}) {
                    const Pose pole = outOf(props.at(row), {0.0, y, 0.0, 0.0, 0.0, 0.0});
                    nearest_pole = std::min(nearest_pole, std::hypot(pole[X] - pose[X], pole[Y] - pose[Y]));
                }
            }
        }

        const Pose octagon = into(props.at("octagon"), pose);
        const double from_middle = std::hypot(octagon[X], octagon[Y]);
        const bool inside = from_middle < 1.386;
        turned_since += turn;
        const int objects = static_cast<int>(in_baskets.size());
        if (inside && std::fabs(v[YAW]) < 0.1 && objects > 0) {
            const int turns = static_cast<int>((std::fabs(turned_since) + 0.5) / (2.0 * M_PI));
            if (turns > 0 && std::abs(turns - objects) <= 1) {
                award("turns", std::to_string(turns), turns == objects ? 1000.0 : 500.0);
            }
        }
        if (!under && inside) {
            award("surface", from_middle < 0.78 ? "" : "partly", from_middle < 0.78 ? 800.0 : 400.0);
            if (!held.empty()) {
                award("surface with " + held, "", 400.0);
            }
            for (const auto &[name, picture] : props) {
                const double off = std::atan2(picture[Y] - pose[Y], picture[X] - pose[X]) - pose[YAW];
                // Not one that it only turns past.
                const bool faces = std::fabs(v[YAW]) < 0.1 && std::fabs(normalizeAngle(off)) < M_PI / 8.0;
                if (name.starts_with("image_") && (faced_for[name] = faces ? faced_for[name] + DT : 0.0) > 1.5) {
                    const std::string right = "image_" + role_taken + (objects > 1 ? "_2" : "_1");
                    const bool ours = name.starts_with("image_" + role_taken);
                    award("image", name, name == right && objects > 0 ? 700.0 : ours ? 400.0 : 200.0);
                }
            }
        } else {
            faced_for.clear();
        }
        checkBreach(under, inside);
    }

    void checkBreach(const bool under, const bool inside) {
        if (submerged && !under && !inside && !breached) {
            breached = true;
            for (const TaskRecord &task : node->progress.tasks) {
                // The last one is a bet with nothing left to lose
                const bool lost = task.state == MissionNode::TaskMsg::RUNNING && task.name != "octagon_last";
                lost_in = lost ? task.name : lost_in;
            }
        }
    }

    static constexpr int VOTES = 3;  // for what a picture shows, before sub_vision says it

    const Layout layout;
    MissionNode *node = nullptr;

    Pose estimate{};      // the vehicle's in odom, whose origin is where it was released
    Pose reckoned{};      // and in truth, when that was worked out
    Pose targets_odom{};  // as sub_control has them
    std::array<std::uint8_t, 6> mode{};
    std::array<double, 6> limit{1, 1, 1, 1, 1, 1};
    std::array<double, 6> streamed{};
    std::array<double, 6> v{};
    double bottom_lost = 0.0;  // s of the run, until when the DVL has lost it
    bool surfacing = false;
    double stream_ends = 0.0;
    std::uint64_t taken_up = 0;
    int ticks = 0;

    std::map<std::string, Track> tracks;
    std::map<std::string, Pose> ghosts;
    unsigned last_id = 0;
    bool gate_is_next = false;
    bool octagon_is_next = scenario.next_octagon;
    int panels_read = 0;
    int prints_read = 0;
    bool sorted_out = false;
    std::mt19937 random;
    std::normal_distribution<double> normal;

    bool submerged = false;
    bool faced = false;
    bool left_lane = false;
    bool away = false;
    QuarterTurns style;
    std::set<std::string> filled;
    std::vector<std::string> shots;
    bool jaws_open = true;
    std::string held;
    double from_start = 0.0;  // m s: how far from there, and for how long
    std::set<std::string> in_baskets;
    double turned_since = 0.0;
    std::map<std::string, double> faced_for;
    bool pinger_missed = false;
};
