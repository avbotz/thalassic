#include "sub_mission/parameters.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace sub_mission {

namespace {

constexpr std::array REQUIRED_SIZES = {
    "gate_lane",  "slalom_half_gap", "slalom_2_x",        "slalom_2_y",     "slalom_3_x",
    "slalom_3_y", "hole_large_y",    "hole_large_z",      "hole_small_y",   "hole_small_z",
    "basket_x",   "basket_edge",     "basket_half_width", "octagon_radius",
};

std::vector<std::string> words(const std::string& text) {
    std::istringstream stream(text);
    return {std::istream_iterator<std::string>(stream), {}};
}

double number(const std::string& word) {
    double value = NAN;
    const char* const end = word.data() + word.size();
    const auto [last, error] = std::from_chars(word.data(), end, value);
    return error == std::errc{} && last == end ? value : NAN;
}

void require(const bool holds, const std::string& what) {
    if (!holds) {
        throw std::invalid_argument("sub_mission " + what);
    }
}

}

void MissionParameters::declare(rclcpp::Node& node) {
    for_each(*this, [&](const char* name, auto& value) { value = node.declare_parameter(name, value); });
}

bool MissionParameters::take(const rclcpp::Parameter& parameter) {
    bool taken = false;
    for_each(*this, [&](const char* name, auto& value) {
        if (parameter.get_name() == name) {
            value = parameter.get_value<std::remove_reference_t<decltype(value)>>();
            taken = true;
        }
    });
    return taken;
}

std::vector<rclcpp::Parameter> MissionParameters::as_ros() const {
    std::vector<rclcpp::Parameter> parameters;
    for_each(*this, [&](const char* name, const auto& value) { parameters.emplace_back(name, value); });
    return parameters;
}

void MissionParameters::validate() const {
    require(role == "SURVEY" || role == "SEARCH", "role must be SURVEY or SEARCH");
    require(left_role.empty() || left_role == "SURVEY" || left_role == "SEARCH",
            "left_role must be SURVEY, SEARCH or empty");
    // More would be degrees.
    require(!(std::abs(start_heading) > 3.15), "start_heading must be -3.15 to 3.15 rad, or nan if it is not known");
    require(std::isfinite(run_time) && run_time > 0.0, "run_time must be above 0 s");
    require(std::isfinite(floor) && floor < ceiling && ceiling < 0.0, "needs floor < ceiling < 0 [m, up]");
    solids();
    measures();
    // Groot2Publisher binds the next port too.
    require(groot_port >= 0 && groot_port <= 65534, "groot_port must be 0 (off) or a port up to 65534");
}

bool MissionParameters::has(const std::string& device) const { return std::ranges::count(capabilities, device) > 0; }

std::vector<Solid> MissionParameters::solids() const {
    std::vector<Solid> solids;
    for (const std::string& text : obstacles) {
        const std::vector<std::string> said = words(text);
        if (said.empty()) {
            continue;  // a parameter file cannot have an empty list
        }
        Solid solid{.prop = said[0]};
        solid.left = said.size() > 1 ? number(said[1]) : NAN;
        solid.radius = said.size() > 2 ? number(said[2]) : NAN;
        solid.top = said.size() > 3 ? number(said[3]) : solid.top;
        require(said.size() <= 4 && std::isfinite(solid.left) && solid.radius >= 0.0 && !std::isnan(solid.top),
                "obstacles must be like \"slalom_* 1.524 0.02\", not \"" + text + '"');
        solids.push_back(solid);
    }
    return solids;
}

std::map<std::string, double> MissionParameters::measures() const {
    std::map<std::string, double> measures;
    for (const std::string& text : sizes) {
        const std::vector<std::string> said = words(text);
        const double value = said.size() == 2 ? number(said[1]) : NAN;
        require(std::isfinite(value), "sizes must be like \"gate_lane 0.74\", not \"" + text + '"');
        measures[said[0]] = value;
    }
    for (const char* name : REQUIRED_SIZES) {
        require(measures.contains(name), std::string("sizes lack ") + name);
    }
    return measures;
}

}
