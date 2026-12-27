#include "referee.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include "game.hpp"

namespace {

// Where the vehicle's tools are, by sub_description's vehicle.yaml, m from base_link.
constexpr std::array<Place, 2> DROPPERS = {{{-0.3575, 0.193}, {-0.3575, 0.225}}};
constexpr std::array<Place, 2> TUBES = {{{0.35, -0.009676, 0.0, -0.05146}, {0.35, 0.010095, 0.0, -0.05146}}};
constexpr Place GRASP = {-0.350735, -0.073819, 0.0, -0.241335};

constexpr double MARKER = 0.02;        // m, half of one
constexpr double TORPEDO = 0.0127;     // m, half of one
constexpr double TORPEDO_RANGE = 1.7;  // m
const double CRATE = game_number("props.bins.opening") / 2.0;
const double BOARD = game_number("props.torpedo_board.size") / 2.0;
const double POLE_SPACING = game_number("props.slalom.spacing");
const double GATE = game_number("props.gate.half_width");
const double OCTAGON = game_number("props.octagon.radius");
const double BASKET_LENGTH = game_number("props.table.baskets.size.0");
const double BASKET_WIDTH = game_number("props.table.baskets.size.1");
// From the octagon's middle, with all of the hull inside.
const double WHOLE_HULL = OCTAGON - std::hypot(Hull::FRONT, Hull::SIDE);

double points_for(const std::string &what) { return game_number("points." + what); }

}  // namespace

void QuarterTurns::turn(const double by) {
    angle_ += by;
    for (const int step : {1, -1}) {
        const int reached = quarter_ + step;
        if (step * (angle_ - reached * PI / 2.0) >= -10.0 * DEG) {
            count += reached != before_ ? 1 : 0;
            before_ = std::exchange(quarter_, reached);
        }
    }
}

Referee::Referee(const Scenario &scenario, Props &props, const Hull &hull, Dice &dice)
    : role(scenario.passed_gate ? scenario.role : ""),
      scenario_(scenario),
      props_(props),
      hull_(hull),
      dice_(dice),
      left_lane_((scenario.role == "SEARCH") == scenario.swapped) {}

void Referee::award(const std::string &name, const std::string &what, const double points) {
    if (role.empty() || over_) {
        return;  // nothing scores before the gate
    }
    const auto had = awards.find(name);
    if (had == awards.end() || had->second.points < points) {
        awards[name] = {what, points, time_};
    }
}

void Referee::judge(const Place &before, const double time) {
    if (over_) {
        return;
    }
    time_ = time;
    const bool under = hull_.pose.z + Hull::TOP < 0.0;
    const double turn = wrap(hull_.pose.yaw - before.yaw);
    submerged_ = submerged_ || under;
    judge_gate(before, turn, under);
    if (!role.empty()) {
        judge_slalom(before);
        judge_octagon(turn, under);
    }
    const bool inside = !role.empty() && distance_between(props_.at("octagon"), hull_.pose) < OCTAGON;
    if (submerged_ && !under && !inside) {
        breached = true;
        end();
    }
}

void Referee::judge_gate(const Place &before, const double turn, const bool under) {
    const Place was = to_frame(props_.at("gate"), before), now = to_frame(props_.at("gate"), hull_.pose);
    const bool between = std::fabs(now.y) < GATE && now.z < 0.0;
    const double away = std::hypot(now.x, std::max(std::fabs(now.y) - GATE, 0.0));
    // Turning towards the gate is no style.
    faced_gate_ = faced_gate_ || (under && std::cos(now.yaw) > 0.7);
    if (away < 3.0 && faced_gate_) {
        style_.turn(turn);
    } else {
        style_ = {};
    }
    if (role.empty() && was.x < 0.0 && now.x >= 0.0 && between) {
        left_lane_ = now.y > 0.0;
        role = left_lane_ == scenario_.swapped ? "SEARCH" : "SURVEY";
        award("gate", left_lane_ ? "left lane" : "right lane", points_for("gate"));
        award("control", hull_.hits.empty() ? "clean" : "touched",
              hull_.hits.empty() ? points_for("maintain_control") : 0.0);
        award("role", role, role == scenario_.role ? points_for("random_role") : 0.0);
        if (scenario_.turned != 0.0) {
            award("coin flip", "", points_for("coin_flip"));
        }
    }
    award("style", "yaw", points_for("style_yaw") * std::min<double>(points_for("style_max_turns"), style_.count));
    was_away_ = !role.empty() && (was_away_ || away > 3.0);
    if (was.x >= 0.0 && now.x < 0.0 && between && was_away_ && under) {
        award("home", "", points_for("return_home"));
    }
}

void Referee::judge_slalom(const Place &before) {
    for (const std::string row : {"slalom_1", "slalom_2", "slalom_3"}) {
        const Place was = to_frame(props_.at(row), before), now = to_frame(props_.at(row), hull_.pose);
        if (was.x < 0.0 && now.x >= 0.0 && std::fabs(now.y) < POLE_SPACING) {
            rows.insert(row);
            const bool right = (now.y > 0.0) == left_lane_;
            award(row, right ? "the right side" : "the wrong side",
                  points_for(right ? "slalom_correct" : "slalom_any"));
            award(row + " depth", "", points_for("slalom_depth"));
        }
    }
}

void Referee::judge_octagon(const double turn, const bool under) {
    const Place &middle = props_.at("octagon");
    const double from_middle = distance_between(middle, hull_.pose);
    const bool inside = from_middle < OCTAGON;
    const bool turning = std::fabs(hull_.velocity.yaw) >= 0.1;
    const int objects = static_cast<int>(in_baskets_.size());
    turned_ += turn;
    if (inside && !turning && objects > 0) {
        const int turns = static_cast<int>((std::fabs(turned_) + 0.5) / (2.0 * PI));
        if (turns > 0 && std::abs(turns - objects) <= 1) {
            award("turns", std::to_string(turns), points_for(turns == objects ? "basket_turns" : "basket_turns_close"));
        }
    }
    if (under || !inside) {
        faced_for_.clear();
        return;
    }
    const bool whole = from_middle < WHOLE_HULL;
    award("surface", whole ? "" : "partly", points_for("octagon_surface") / (whole ? 1.0 : 2.0));
    if (!held.empty()) {
        award("shown " + held, "", points_for("octagon_with_object"));
    }
    for (const auto &[name, picture] : props_) {
        if (!name.starts_with("image_")) {
            continue;
        }
        const double bearing = std::atan2(picture.y - hull_.pose.y, picture.x - hull_.pose.x);
        const bool faced = !turning && std::fabs(wrap(bearing - hull_.pose.yaw)) < PI / 8.0;
        faced_for_[name] = faced ? faced_for_[name] + Hull::DT : 0.0;
        if (faced_for_[name] > 1.5) {
            const std::string best = "image_" + role + (objects > 1 ? "_2" : "_1");
            const bool ours = name.starts_with("image_" + role);
            award("image", name,
                  points_for(name == best && objects > 0 ? "octagon_image_correct"
                             : ours                      ? "octagon_image_role"
                                                         : "octagon_image_any"));
        }
    }
}

// What is left of the time counts after a row, a marker or torpedo that hit, and surfacing with all of the hull inside.
void Referee::end() {
    const auto surfaced = awards.find("surface");
    const bool earned = points("slalom_") > 0.0 && (!shots_.empty() || points("marker") > 0.0) &&
                        surfaced != awards.end() && surfaced->second.points >= points_for("octagon_surface");
    award("time", "left", earned ? (scenario_.run_time - time_) / 60.0 * points_for("minute_left") : 0.0);
    over_ = true;
}

void Referee::drop_marker(const int marker) {
    const Place at = from_frame(hull_.pose, DROPPERS.at(marker));
    std::string hit = "beside the crates";
    double points = 0.0;
    for (const auto &[name, crate] : props_) {
        const Place off = to_frame(crate, at);
        if (name.starts_with("bin_") && std::max(std::fabs(off.x), std::fabs(off.y)) <= CRATE - MARKER) {
            const bool first = name.starts_with("bin_" + role) && filled_.insert(name).second;
            hit = name;
            points = points_for(first ? "bin_correct" : "bin_any");
        }
    }
    award("marker " + std::to_string(marker), hit, points);
}

void Referee::fire_torpedo(const int torpedo) {
    const Place &board = props_.at("torpedo_board");
    const Place tube = to_frame(board, from_frame(hull_.pose, TUBES.at(torpedo)));
    const Errors &errors = scenario_.errors;
    const double left = tube.yaw + errors.tubes[0] + dice_.within(errors.scatter);
    const double up = errors.tubes[1] + dice_.within(errors.scatter);
    const double range = -tube.x / std::cos(left);
    const double y = tube.y + range * std::sin(left);
    const double z = tube.z + range * std::tan(up);
    const double from_board = -to_frame(board, from_frame(hull_.pose, {Hull::FRONT, 0.0})).x;
    std::string hit = "past the board";
    double points = 0.0;
    if (tube.x < 0.0 && std::cos(tube.yaw) > 0.7 && range < TORPEDO_RANGE) {
        if (std::max(std::fabs(y), std::fabs(z)) < BOARD) {
            hit = "the board";
            points = points_for("torpedo_any") / 2.0;
        }
        for (const auto &[name, opening] : props_) {
            const std::string size = name.substr(name.rfind('_') + 1);
            const Place middle = to_frame(board, opening);
            if (name.starts_with("opening_") &&
                std::hypot(middle.y - y, middle.z - z) <
                    game_number("props.torpedo_board.diameters." + size) / 2.0 - TORPEDO) {
                hit = name;
                points = points_for("torpedo_any") +
                         (from_board >= game_number("limits.farther") ? points_for("torpedo_farther")
                          : from_board >= game_number("limits.far")   ? points_for("torpedo_far")
                                                                      : 0.0);
                shots_.push_back(name);
            }
        }
    }
    award("torpedo " + std::to_string(torpedo), hit, points);
    if (shots_ == std::vector<std::string>{"opening_" + role + "_large", "opening_" + role + "_small"}) {
        award("sequence", "large, then small", points_for("torpedo_sequence") - 2.0 * points_for("torpedo_any"));
    }
}

void Referee::move_gripper(const bool open) {
    const Place grasp = from_frame(hull_.pose, GRASP);
    if (!open) {
        for (auto &[name, object] : props_) {
            const double off = std::hypot(object.x - grasp.x, object.y - grasp.y, object.z - 0.02 - grasp.z);
            if (hull_.jaws_open && name.starts_with("object_") && off < 0.05) {
                held = name;
                in_baskets_.erase(name);
            }
        }
        return;
    }
    if (held.empty()) {
        return;
    }
    const std::string object = std::exchange(held, "");
    award("drop " + object, "let go", points_for("octagon_drop_object"));
    props_.at(object).z = -2.0;  // off the table, sub_vision has nothing to say of it
    for (const char *of : {"SURVEY", "SEARCH"}) {
        const Place &basket = props_.at(std::string("basket_") + of);
        const Place off = to_frame(basket, grasp);
        if (std::fabs(off.x) < BASKET_LENGTH / 2.0 && std::fabs(off.y) < BASKET_WIDTH / 2.0) {
            const bool own = object.starts_with(std::string("object_") + of);
            award("basket " + object, of, points_for(own ? "basket_correct" : "basket_any"));
            in_baskets_.insert(object);
            turned_ = 0.0;
            // Where it is still to be seen, and could be taken out again.
            props_.at(object) = {grasp.x, grasp.y, 0.0, basket.z - 0.1};
        }
    }
}

double Referee::score() const { return points(""); }

double Referee::points(const std::string &prefix) const {
    double total = 0.0;
    for (const auto &[name, award] : awards) {
        total += name.starts_with(prefix) ? award.points : 0.0;
    }
    return total;
}

std::string Referee::report() const {
    std::vector<std::pair<std::string, Award>> given(awards.begin(), awards.end());
    std::ranges::sort(given, {}, [](const auto &entry) { return entry.second.time; });
    const auto whole = [](const double number) { return std::to_string(static_cast<int>(number)); };
    std::string text;
    for (const auto &[name, award] : given) {
        text += whole(award.time) + " s  " + name + ": " + award.what + ", " + whole(award.points) + "\n";
    }
    for (const auto &[hit, when] : hull_.hits) {
        text += "hit " + hit + " after " + whole(when) + " s\n";
    }
    text += breached ? "breached outside the octagon\n" : "";
    return text + whole(score()) + " points in " + whole(time_) + " s\n";
}
