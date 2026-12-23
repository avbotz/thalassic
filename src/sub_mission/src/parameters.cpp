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
    visit("start_heading", parameters.start_heading);
    visit("run_time", parameters.run_time);
    visit("start_delay", parameters.start_delay);
    visit("ceiling", parameters.ceiling);
    visit("floor", parameters.floor);
    visit("capabilities", parameters.capabilities);
    visit("obstacles", parameters.obstacles);
    visit("groot_port", parameters.groot_port);
}

// The whole word, or nan.
double number(const std::string &word) {
    double value = NAN;
    const char *const end = word.data() + word.size();
    const auto [last, error] = std::from_chars(word.data(), end, value);
    return error == std::errc{} && last == end ? value : NAN;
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
    require(!std::isinf(start_heading), "start_heading must be an angle [rad], or nan if it is not known");
    require(std::isfinite(run_time) && run_time > 0.0, "run_time must be above 0 s");
    require(std::isfinite(start_delay) && start_delay >= 0.0, "start_delay must be 0 s or more");
    require(std::isfinite(floor) && floor < ceiling && ceiling < 0.0, "needs floor < ceiling < 0 [m, up]");
    solids();
    // Groot2Publisher binds the next port too.
    require(groot_port >= 0 && groot_port <= 65534, "groot_port must be 0 (off) or a port up to 65534");
}

std::vector<Solid> MissionParameters::solids() const {
    std::vector<Solid> solids;
    for (const std::string &text : obstacles) {
        std::istringstream stream(text);
        const std::vector<std::string> words(std::istream_iterator<std::string>(stream), {});
        if (words.empty()) {
            continue;  // what arguments() makes of an empty list
        }
        Solid solid{.prop = words[0]};
        solid.left = words.size() > 1 ? number(words[1]) : NAN;
        solid.radius = words.size() > 2 ? number(words[2]) : NAN;
        solid.top = words.size() > 3 ? number(words[3]) : solid.top;
        if (words.size() > 4 || !std::isfinite(solid.left) || !(solid.radius >= 0.0) || std::isnan(solid.top)) {
            throw std::invalid_argument("sub_mission obstacles must be like \"slalom_* 1.524 0.02\", not \"" + text +
                                        '"');
        }
        solids.push_back(solid);
    }
    return solids;
}

std::vector<std::string> MissionParameters::arguments() const {
    std::vector<std::string> arguments;
    each(*this, [&](const char *name, const auto &value) {
        std::string text = rclcpp::Parameter(name, value).value_to_string();
        // A node does not start with an empty list, which has no type.
        text = text == "[]" ? "['']" : text;
        arguments.insert(arguments.end(), {"-p", name + (":=" + text)});
    });
    return arguments;
}
