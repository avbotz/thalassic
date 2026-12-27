#include "scenario.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {

// The handbook's rows.
const std::array<std::array<double, 2>, 3> DRAWN = {
    {{0.0, 0.0},
     {game_number("props.slalom.rows.1.0"), game_number("props.slalom.rows.1.1")},
     {game_number("props.slalom.rows.2.0"), game_number("props.slalom.rows.2.1")}}};

// The second from the other side of the pool: once through the gate, all the rest lies behind the vehicle.
const Layout ACROSS = {"across",
                       {17.80, 0.00, 0.0},
                       {-2.67, -2.33, PI},
                       DRAWN,
                       {{{-1.67, -0.23, -2.89}, {-7.67, -2.10, 1.28}}},
                       {-6.01, 3.38, -1.14},
                       {-11.12, 3.31, 2.84},
                       {-15.81, -4.02, PI}};

}  // namespace

const std::vector<Layout> LAYOUTS = {
    {"A",
     {3.11, 0.21, 0.5},
     {4.93, 3.08, -0.5},
     DRAWN,
     {{{2.16, 0.13, 0.32}, {10.26, 2.42, 1.16}}},
     {13.54, 10.03, 0.5},
     {13.62, -1.59, -0.5},
     {20.86, 6.10, 1.0}},
    {"C",
     {2.70, 1.04, 0.0},
     {2.67, 2.33, 0.0},
     DRAWN,
     {{{1.67, 0.23, 0.25}, {7.67, 2.10, -1.86}}},
     {6.01, -3.38, 2.0},
     {11.12, -3.31, -0.3},
     {15.81, 4.02, 0.0}},
    {"D",
     {2.85, 0.0, 0.0},
     {2.37, 1.41, 0.0},
     DRAWN,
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
     DRAWN,
     {{{1.60, -0.10, -0.27}, {8.60, -1.61, 1.60}}},
     {8.39, 5.70, 1.00},
     {13.20, 5.29, 0.0},
     {15.90, -0.71, 1.57}},
};

Layout layout_of(const Scenario &scenario) {
    if (scenario.layout == ACROSS.name) {
        Layout across = ACROSS;
        across.gate = scenario.gate.value_or(across.gate);
        return across;
    }
    const auto found = std::ranges::find(LAYOUTS, scenario.layout, &Layout::name);
    if (found == LAYOUTS.end()) {
        throw std::invalid_argument("there is no layout " + scenario.layout);
    }
    Layout layout = *found;
    layout.gate = scenario.gate.value_or(layout.gate);
    return layout;
}

Scenario pool(const unsigned seed) {
    std::mt19937 random(~seed);  // another stream than the course's own
    const auto within = [&](const double limit) { return std::uniform_real_distribution(-limit, limit)(random); };
    Scenario scenario;
    scenario.seed = seed;
    scenario.layout = LAYOUTS[seed % LAYOUTS.size()].name;
    scenario.role = random() % 2 == 0 ? "SURVEY" : "SEARCH";
    scenario.swapped = random() % 2 == 0;
    scenario.turned = std::array{PI / 2.0, -PI / 2.0, PI, PI}[random() % 4];
    scenario.map_error = 0.0;
    scenario.moved = 0.5;
    scenario.moved_up = scenario.moved_yaw = 0.15;
    // Of a look, in which the front camera takes 1.6 frames. The four pictures on the gate, or the board, each count.
    scenario.recall = {{"", 0.03},        {"gate", 0.15},  {"panel", 0.12}, {"torpedo_board", 0.24},
                       {"opening_", 0.5}, {"print", 0.12}, {"bin_", 0.06}};
    scenario.drift = 0.0;
    scenario.errors = {.start = {within(0.3), within(0.3), within(10.0 * DEG)},
                       .bearing = within(10.0 * DEG),
                       .gyro_scale = within(0.003),
                       .gyro_drift = within(1.0 * DEG / 60.0),
                       .dvl_scale = within(0.01),
                       .dvl_turn = within(1.0 * DEG),
                       .gaps = 1.0,
                       .gap = 3.0,
                       .cameras = {within(1.0 * DEG), within(1.0 * DEG), within(1.0 * DEG)},
                       .focal = within(0.02),
                       .late = std::fabs(within(0.05)),
                       .tubes = {within(1.0 * DEG), within(1.0 * DEG)},
                       .scatter = 2.0 * DEG};
    // By sub_vision's code, from where the map was known to be in 71 recorded searches.
    scenario.misnamed = within(1.0) > 0.7;
    return scenario;
}

Scenario scenario_of(const std::string &words) {
    static const std::map<std::string, std::string Scenario::*> texts = {{"layout", &Scenario::layout},
                                                                         {"mission", &Scenario::mission},
                                                                         {"role", &Scenario::role},
                                                                         {"left_role", &Scenario::left_role}};
    static const std::map<std::string, double Scenario::*> numbers = {
        {"ceiling", &Scenario::ceiling},       {"floor", &Scenario::floor},
        {"clarity", &Scenario::clarity},       {"dark_from", &Scenario::dark_from},
        {"dark_to", &Scenario::dark_to},       {"drift", &Scenario::drift},
        {"dvl_off", &Scenario::dvl_off},       {"dvl_period", &Scenario::dvl_period},
        {"gate_range", &Scenario::gate_range}, {"kill_vision", &Scenario::dark_from},
        {"map", &Scenario::map_error},         {"moved", &Scenario::moved},
        {"moved_yaw", &Scenario::moved_yaw},   {"run_time", &Scenario::run_time},
        {"sigma", &Scenario::map_sigma},       {"speed", &Scenario::speed},
        {"too_high", &Scenario::too_high},     {"turned", &Scenario::turned}};
    static const std::map<std::string, bool Scenario::*> flags = {
        {"board_read", &Scenario::board_read}, {"known", &Scenario::heading_known},
        {"mirrored", &Scenario::mirrored},     {"next_octagon", &Scenario::next_octagon},
        {"panels", &Scenario::panels},         {"passed", &Scenario::passed_gate},
        {"swapped", &Scenario::swapped}};
    static const std::map<std::string, double Place::*> gate = {
        {"gate_x", &Place::x}, {"gate_y", &Place::y}, {"gate_yaw", &Place::yaw}};

    // The errors of a pool come first, wherever they are named.
    const std::size_t errors = words.find("pool=");
    Scenario s = errors == std::string::npos ? Scenario{} : pool(std::stoul(words.substr(errors + 5)));
    std::map<std::string, double> gate_words;
    std::istringstream stream(words);
    for (std::string word; stream >> word;) {
        const std::string key = word.substr(0, word.find('=')), value = word.substr(word.find('=') + 1);
        const std::string name = value.substr(0, value.find(':')), prefix = name == "ALL" ? "" : name;
        const auto number = [&] { return std::stod(value.substr(value.find(':') + 1)); };
        const auto last_number = [&] { return std::stod(value.substr(value.rfind(':') + 1)); };
        if (texts.contains(key)) {
            s.*texts.at(key) = value == "truth" ? (s.swapped ? "SEARCH" : "SURVEY") : value;
        } else if (numbers.contains(key)) {
            s.*numbers.at(key) = number();
        } else if (flags.contains(key)) {
            s.*flags.at(key) = value == "1";
        } else if (gate.contains(key)) {
            gate_words[key] = number();
        } else if (key == "seed") {
            s.seed = std::stoul(value);
        } else if (key == "jitter") {
            s.moved = number();
            s.moved_yaw = 0.4 * s.moved;
        } else if (key == "unseen") {
            s.unseen.insert(prefix);
        } else if (key == "recall") {
            s.recall.insert_or_assign(prefix, number());
        } else if (key == "late") {
            s.late[prefix] = number();
        } else if (key == "gone") {
            s.gone[prefix] = number();
        } else if (key == "head_err") {
            s.errors.bearing = number() * DEG;
        } else if (key == "wall") {
            s.walls.push_back({std::stod(name) * DEG, number()});
        } else if (key == "fitted") {
            s.capabilities = value.empty() ? std::vector<std::string>{} : std::vector{value};
        } else if (key == "grabber") {
            s.capabilities.push_back("grabber");
        } else if (key == "dvl") {
            s.dvl_period = number() > 0.0 ? s.dvl_period : s.dvl_off;  // else it is always off
        } else if (key == "caught") {
            s.caught_from = std::stod(name);
            s.caught_to = number();
        } else if (key == "shift") {
            s.shifted[prefix] = {number(), last_number()};
        } else if (key == "ghost") {
            s.ghosts[name] = {number(), last_number(), 0.0, -1.2};
        } else if (key == "fails") {
            s.jammed.insert(value);
        } else if (key == "crash") {
            s.crashes.push_back(number());
        } else if (key != "pool" && key != "tag") {
            throw std::invalid_argument("no scenario knows " + word);
        }
    }
    for (const auto &[key, given] : gate_words) {
        s.gate = s.gate.value_or(layout_of(s).gate);
        (*s.gate).*gate.at(key) = given;
    }
    return s;
}
