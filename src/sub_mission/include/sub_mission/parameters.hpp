#pragma once

#include <cstdint>
#include <limits>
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
    std::string mission;          // name (resources/missions/<name>.xml) or path
    std::string role = "SURVEY";  // or SEARCH
    // The gate's bearing from the heading at the release, rad, counter-clockwise; nan if unknown.
    double start_heading = std::numeric_limits<double>::quiet_NaN();
    double run_time = 900.0;   // s of the run
    double start_delay = 0.0;  // from the release to the first move, for the diver to let go, s
    // Where base_link's z must stay, except to surface in the octagon, m.
    double ceiling = -0.55;
    double floor = -1.75;
    // What is fitted: torpedoes, droppers, grabber, hydrophones.
    std::vector<std::string> capabilities = {"torpedoes", "droppers"};
    // Each a Solid in words: "slalom_* 1.524 0.02", or with a top "table 0.0 0.72 0.11".
    std::vector<std::string> obstacles;
    std::int64_t groot_port = 5555;  // of the Groot2 live view, which takes the next one too; 0 turns it off

    // Declares them on the node and takes its values.
    void declare(rclcpp::Node &node);
    // Takes over one that changed. False if it is none of these.
    bool take(const rclcpp::Parameter &parameter);
    // Throws std::invalid_argument, naming what no mission can run with.
    void validate() const;
    // The obstacles. Throws std::invalid_argument if one of them is none.
    std::vector<Solid> solids() const;
    // For a command line: -p role:=SEARCH ...
    std::vector<std::string> arguments() const;
};
