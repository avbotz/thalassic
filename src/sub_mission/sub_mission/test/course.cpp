#include "course.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>

#include "game.hpp"

namespace {

const double FLOOR = -game_number("pool.depth");  // m
constexpr double GATE_BAR = -0.2;                 // m, of the origins that the course hangs or stands somewhere
constexpr double POLES = -1.2;
constexpr double BOARD = -1.223;

// Where the drawing has everything.
Props drawn(const Scenario &scenario) {
    const Layout layout = layout_of(scenario);
    const Place gate = {layout.gate.x, layout.gate.y, layout.gate.yaw, 0.0};
    Props props;
    // At `local` of a place that is given from the gate.
    const auto put = [&](const std::string &name, const Place &where, const Place &local) {
        props[name] = from_frame(gate, from_frame(where, local));
    };
    put("gate", {}, {0.0, 0.0, 0.0, GATE_BAR});
    for (int i = 0; i < 2; ++i) {
        put(std::format("path_{}", i + 1), layout.paths[i], {0.0, 0.0, 0.0, FLOOR + game_number("props.path.height")});
    }
    for (int i = 0; i < 3; ++i) {
        put(std::format("slalom_{}", i + 1), layout.slalom, {layout.rows[i][0], layout.rows[i][1], 0.0, POLES});
    }
    put("torpedo_board", layout.board, {0.0, 0.0, 0.0, BOARD});
    put("octagon", layout.octagon, {});
    const double top = FLOOR + game_number("props.table.height");
    put("table", layout.octagon, {0.0, 0.0, 0.0, top});

    // What is on them goes by the art of each role.
    for (const std::string role : {"SURVEY", "SEARCH"}) {
        const std::string art = "roles." + role + ".";
        for (int i = 0, crates = 0; i < 4; ++i) {
            const std::string crate = std::format("props.bins.crates.{}.", i);
            if (game_word(crate + "art") == game_word(art + "bin")) {
                put(std::format("bin_{}_{}", role, ++crates), layout.bins,
                    {game_number(crate + "at.0"), game_number(crate + "at.1"), 0.0,
                     FLOOR + game_number(crate + "rim")});
            }
        }
        for (const std::string size : {"large", "small"}) {
            const std::string opening =
                std::format("props.torpedo_board.layouts.{}.openings.{}.", scenario.swapped ? "v2" : "v1",
                            game_word(art + "openings." + size));
            put("opening_" + role + "_" + size, layout.board,
                {0.0, game_number(opening + "0"), 0.0, BOARD + game_number(opening + "1")});
        }
        for (int i = 0; i < 4; ++i) {
            const std::string picture = game_word(std::format("props.octagon.pictures.{}", i));
            const double radius = game_number("props.octagon.radius"), angle = i * PI / 2.0;
            for (int n = 0; n < 2; ++n) {
                if (picture == game_word(std::format("{}images.{}", art, n))) {
                    put(std::format("image_{}_{}", role, n + 1), layout.octagon,
                        {radius * std::cos(angle), radius * std::sin(angle), angle,
                         game_number("props.octagon.picture.z")});
                }
            }
        }
        const bool at_front = game_word("props.table.basket_order.0") == game_word(art + "basket");
        put("basket_" + role, layout.octagon,
            {(at_front ? 1.0 : -1.0) * game_number("props.table.baskets.x"), 0.0, 0.0,
             top + game_number("props.table.baskets.rim")});
    }

    // The objects lie anywhere on the table.
    static const std::map<std::string, Place> objects = {{"SURVEY_1", {-0.14, 0.07}},
                                                         {"SURVEY_2", {0.22, 0.13}},
                                                         {"SEARCH_1", {0.13, -0.12}},
                                                         {"SEARCH_2", {-0.08, -0.18}}};
    for (const auto &[name, at] : objects) {
        const std::string object = game_word(std::format("roles.{}.objects.{}", name.substr(0, 6), name.back() - '1'));
        const std::string shape = game_word("props.table.object_shapes." + object);
        put("object_" + name, layout.octagon,
            {at.x, at.y, 0.0, top + game_number("props.table.objects." + shape + ".height")});
    }
    return props;
}

// Where it was put up. Each part of it, by the prefixes of what belongs together, is moved as a whole.
Props built(const Scenario &scenario, Dice &dice) {
    static const std::vector<std::vector<std::string>> parts = {
        {"path_1"},
        {"path_2"},
        {"slalom_"},
        {"bin_"},
        {"torpedo_board", "opening_"},
        {"octagon", "image_", "table", "basket_", "object_"},
        {"gate"},
    };
    Props props = drawn(scenario);
    for (const auto &together : parts) {
        const Place &first = props.lower_bound(together.front())->second;
        const Place from = {first.x, first.y};
        Place to = from;
        to.x += dice.within(scenario.moved);
        to.y += dice.within(scenario.moved);
        to.yaw = dice.within(scenario.moved_yaw);
        to.z = together.front() == "octagon" ? 0.0 : dice.within(scenario.moved_up);
        if (const auto by = scenario.shifted.find(together.front()); by != scenario.shifted.end()) {
            to.x += by->second[0];
            to.y += by->second[1];
        }
        for (auto &[name, prop] : props) {
            if (std::ranges::any_of(together, [&name = name](const auto &kind) { return name.starts_with(kind); })) {
                prop = from_frame(to, to_frame(from, prop));
            }
        }
    }
    return props;
}

// From where the vehicle is put down, less how far to the side of x the drawing has the gate.
double typed_bearing(const Scenario &scenario, const Place &gate) {
    const Place &start = scenario.errors.start;
    const Place on_drawing = layout_of(scenario).gate;
    const double aside = std::atan2(gate.y - start.y, gate.x - start.x) - std::atan2(on_drawing.y, on_drawing.x);
    return wrap(aside + scenario.turned - start.yaw + scenario.errors.bearing);  // nobody says more than 180 degrees
}

}  // namespace

Course::Course(const Scenario &given)
    : scenario(given),
      dice(scenario.seed),
      props(built(scenario, dice)),
      hull(scenario, props),
      bearing(typed_bearing(scenario, props.at("gate"))),
      vision(scenario, props, drawn(scenario), hull, bearing, dice),
      referee(scenario, props, hull, dice),
      seen(vision.look(0.0)) {}

void Course::step() {
    time += Hull::DT;
    if (scenario.meanwhile) {
        scenario.meanwhile(time);
    }
    const Errors &errors = scenario.errors;
    if (errors.gaps > 0.0 && time > gap_ends_ && dice.chance(errors.gaps / 60.0 * Hull::DT)) {
        gap_ends_ = time + errors.gap;
    }
    const bool dvl_off = std::isfinite(scenario.dvl_period) && std::fmod(time, scenario.dvl_period) < scenario.dvl_off;
    hull.dvl = time >= gap_ends_ && !dvl_off;
    hull.caught = time > scenario.caught_from && time < scenario.caught_to;
    const Place before = hull.pose;
    hull.step(time);
    referee.judge(before, time);

    seen.reset();
    constexpr int LOOK = static_cast<int>(Vision::LOOK / Hull::DT + 0.5);
    if (++steps_ % LOOK != 0) {
        return;
    }
    if (!(time > scenario.dark_from && time < scenario.dark_to)) {
        seen = vision.look(time);
    }
}

bool Course::move_servo(const std::string &payload, const bool open) {
    if (payload == "grabber") {
        referee.move_gripper(open);
        hull.jaws_open = open;
        vision.held = referee.held;
        if (!open && !referee.held.empty()) {
            vision.forget(referee.held);
        }
        return true;
    }
    if (scenario.jammed.contains(payload)) {
        return false;
    }
    if (open) {
        const int which = payload.back() - '0';
        payload.starts_with("torpedo") ? referee.fire_torpedo(which) : referee.drop_marker(which);
    }
    return true;
}
