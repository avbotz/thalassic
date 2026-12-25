#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "rclcpp/node.hpp"
#include "rclcpp/parameter.hpp"

// Something that stands in the water, for the vehicle to go around, or over.
struct Solid {
    std::string prop;     // it belongs to; slalom_* is each of them
    double left = 0.0;    // of the prop's origin, m
    double radius = 0.0;  // from above, m
    // How far it reaches above the prop's origin, m; infinite if there is no way over it.
    double top = std::numeric_limits<double>::infinity();
};

// What `mission` runs with, and `restart` takes at each release and hands on.
struct MissionParameters {
    // Name (resources/missions/<name>.xml) or path. Empty for none: then a release does nothing.
    std::string mission;
    std::string role = "SURVEY";  // or SEARCH
    // Whose pictures hang on the gate's left as seen from the start, if the crew said so: SURVEY, SEARCH or empty.
    std::string left_role;
    // The gate's bearing from the heading at the release, rad, counter-clockwise; nan if unknown.
    double start_heading = std::numeric_limits<double>::quiet_NaN();
    double run_time = 900.0;   // s of the run
    double start_delay = 0.0;  // from the release to the first move, for the diver to let go, s
    // Where base_link's z must stay, except to surface in the octagon, m.
    double ceiling = -0.55;
    double floor = -1.75;
    // What is fitted: torpedoes, droppers, grabber, hydrophones.
    std::vector<std::string> capabilities = {"torpedoes", "droppers"};
    bool fitted(const std::string &device) const { return std::ranges::count(capabilities, device) > 0; }
    // Each a Solid in words: "slalom_* 1.524 0.02", or with a top "table 0.0 0.72 0.11".
    std::vector<std::string> obstacles;
    // The season's measures, m, which trees have as @gate_lane and so on: sub_description's Game.sizes says what each
    // is. These are RoboSub 2026's. No mission runs without one of them.
    std::vector<std::string> sizes = {
        "gate_lane 0.7375",         "slalom_half_gap 0.762", "slalom_2_x 2.0",     "slalom_2_y 1.0",
        "slalom_3_x 4.0",           "slalom_3_y 0.4",        "hole_large_y 0.204", "hole_large_z 0.0555",
        "hole_small_y -0.004",      "hole_small_z 0.186",    "basket_x 0.456",     "basket_edge 0.3365",
        "basket_half_width 0.1745", "octagon_radius 1.386",
    };
    std::int64_t groot_port = 5555;  // of the Groot2 live view, which takes the next one too; 0 turns it off

    // Declares them on the node and takes its values.
    void declare(rclcpp::Node &node);
    // Takes over one that changed. False if it is none of these.
    bool take(const rclcpp::Parameter &parameter);
    // Throws std::invalid_argument, naming what no mission can run with.
    void validate() const;
    // The obstacles. Throws std::invalid_argument if one of them is none.
    std::vector<Solid> solids() const;
    // The sizes by name. Throws std::invalid_argument if one of them is none, or missing.
    std::map<std::string, double> measures() const;
    // For a command line: -p role:=SEARCH ...
    std::vector<std::string> arguments() const;
    // For a parameter file.
    std::string yaml() const;
};
