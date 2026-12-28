#pragma once

#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "rclcpp/node.hpp"
#include "rclcpp/parameter.hpp"

namespace sub_mission {

struct Solid {
    std::string prop;  // name, or a prefix ending in *
    double left = 0.0;
    double radius = 0.0;                                   // [m]
    double top = std::numeric_limits<double>::infinity();  // [m] above the prop's origin; infinite: no way over it
};

struct MissionParameters {
    std::string mission;  // name (resources/missions/<name>.xml) or path; empty: a release does nothing
    std::string role = "SURVEY";
    std::string left_role;  // on the gate's left as seen from the start; empty: unknown
    double start_heading = std::numeric_limits<double>::quiet_NaN();  // [rad] of the gate at the release; nan: unknown
    double run_time = 900.0;                                          // [s]
    // [m], base_link's z, except to surface in the octagon.
    double ceiling = -0.55;
    double floor = -1.75;
    std::vector<std::string> capabilities;  // torpedoes, droppers, grabber
    std::vector<std::string> obstacles;     // each a Solid, prop left radius [top]: "table 0.0 0.72 0.11"
    std::vector<std::string> sizes;         // the season's, m: "gate_lane 0.7375"
    std::int64_t groot_port = 5555;         // of Groot2, which takes the next one too; 0: none

    template <class Parameters, class Visit>
    static void for_each(Parameters& parameters, const Visit& visit) {
        visit("mission", parameters.mission);
        visit("role", parameters.role);
        visit("left_role", parameters.left_role);
        visit("start_heading", parameters.start_heading);
        visit("run_time", parameters.run_time);
        visit("ceiling", parameters.ceiling);
        visit("floor", parameters.floor);
        visit("capabilities", parameters.capabilities);
        visit("obstacles", parameters.obstacles);
        visit("sizes", parameters.sizes);
        visit("groot_port", parameters.groot_port);
    }

    void declare(rclcpp::Node& node);
    bool take(const rclcpp::Parameter& parameter);
    std::vector<rclcpp::Parameter> as_ros() const;
    void validate() const;

    bool has(const std::string& device) const;
    std::vector<Solid> solids() const;
    std::map<std::string, double> measures() const;
};

}
