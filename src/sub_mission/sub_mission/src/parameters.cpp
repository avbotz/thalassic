#include "sub_mission/parameters.hpp"

#include <charconv>
#include <cmath>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace {

template <class Parameters, class Visit>
void each(Parameters &parameters, const Visit &visit) {
    visit("mission", parameters.mission);
    visit("role", parameters.role);
    visit("left_role", parameters.left_role);
    visit("start_heading", parameters.start_heading);
    visit("run_time", parameters.run_time);
    visit("start_delay", parameters.start_delay);
    visit("ceiling", parameters.ceiling);
    visit("floor", parameters.floor);
    visit("capabilities", parameters.capabilities);
    visit("obstacles", parameters.obstacles);
    visit("sizes", parameters.sizes);
    visit("groot_port", parameters.groot_port);
}

std::vector<std::string> words(const std::string &text) {
    std::istringstream stream(text);
    return {std::istream_iterator<std::string>(stream), {}};
}

// The whole word, or nan.
double number(const std::string &word) {
    double value = NAN;
    const char *const end = word.data() + word.size();
    const auto [last, error] = std::from_chars(word.data(), end, value);
    return error == std::errc{} && last == end ? value : NAN;
}

// As both a command line and a parameter file take it. Neither takes an empty list, which has no type, or no value.
template <class Value>
std::string yamlOf(const char *name, const Value &value) {
    const std::string text = rclcpp::Parameter(name, value).value_to_string();
    return text == "[]" ? "['']" : text.empty() ? "''" : text;
}

}  // namespace

void MissionParameters::declare(rclcpp::Node &node) {
    each(*this, [&](const char *name, auto &value) { value = node.declare_parameter(name, value); });
}

bool MissionParameters::take(const rclcpp::Parameter &parameter) {
    bool taken = false;
    each(*this, [&](const char *name, auto &value) {
        if (parameter.get_name() == name) {
            value = parameter.get_value<std::remove_reference_t<decltype(value)>>();
            taken = true;
        }
    });
    return taken;
}

void MissionParameters::validate() const {
    const auto require = [](const bool holds, const char *what) {
        if (!holds) {
            throw std::invalid_argument(std::string("sub_mission ") + what);
        }
    };
    require(role == "SURVEY" || role == "SEARCH", "role must be SURVEY or SEARCH");
    require(left_role.empty() || left_role == "SURVEY" || left_role == "SEARCH",
            "left_role must be SURVEY, SEARCH or empty");
    // More are degrees that somebody took for radians.
    require(!(std::abs(start_heading) > 3.15), "start_heading must be -3.15 to 3.15 rad, or nan if it is not known");
    require(std::isfinite(run_time) && run_time > 0.0, "run_time must be above 0 s");
    require(std::isfinite(start_delay) && start_delay >= 0.0, "start_delay must be 0 s or more");
    require(std::isfinite(floor) && floor < ceiling && ceiling < 0.0, "needs floor < ceiling < 0 [m, up]");
    solids();
    measures();
    // Groot2Publisher binds the next port too.
    require(groot_port >= 0 && groot_port <= 65534, "groot_port must be 0 (off) or a port up to 65534");
}

std::vector<Solid> MissionParameters::solids() const {
    std::vector<Solid> solids;
    for (const std::string &text : obstacles) {
        const std::vector<std::string> said = words(text);
        if (said.empty()) {
            continue;  // what arguments() makes of an empty list
        }
        Solid solid{.prop = said[0]};
        solid.left = said.size() > 1 ? number(said[1]) : NAN;
        solid.radius = said.size() > 2 ? number(said[2]) : NAN;
        solid.top = said.size() > 3 ? number(said[3]) : solid.top;
        if (said.size() > 4 || !std::isfinite(solid.left) || !(solid.radius >= 0.0) || std::isnan(solid.top)) {
            throw std::invalid_argument("sub_mission obstacles must be like \"slalom_* 1.524 0.02\", not \"" + text +
                                        '"');
        }
        solids.push_back(solid);
    }
    return solids;
}

std::map<std::string, double> MissionParameters::measures() const {
    std::map<std::string, double> measures;
    for (const std::string &text : sizes) {
        const std::vector<std::string> said = words(text);
        if (said.empty()) {
            continue;
        }
        const double value = said.size() == 2 ? number(said[1]) : NAN;
        if (!std::isfinite(value)) {
            throw std::invalid_argument("sub_mission sizes must be like \"gate_lane 0.74\", not \"" + text + '"');
        }
        measures[said[0]] = value;
    }
    // Found missing by a tree, it would cost that task.
    for (const std::string &text : MissionParameters().sizes) {
        if (const std::string name = words(text)[0]; !measures.contains(name)) {
            throw std::invalid_argument("sub_mission sizes lack " + name);
        }
    }
    return measures;
}

std::vector<std::string> MissionParameters::arguments() const {
    std::vector<std::string> arguments;
    each(*this, [&](const char *name, const auto &value) {
        arguments.insert(arguments.end(), {"-p", name + (":=" + yamlOf(name, value))});
    });
    return arguments;
}

std::string MissionParameters::yaml() const {
    std::string text = "/**:\n  ros__parameters:\n";
    each(*this, [&](const char *name, const auto &value) {
        text += std::string("    ") + name + ": " + yamlOf(name, value) + '\n';
    });
    return text;
}
