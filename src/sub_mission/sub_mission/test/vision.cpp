#include "vision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include "game.hpp"

namespace {

constexpr double LOST_AFTER = 1.0;  // s in view without being recognized
constexpr double PATIENCE = 10.0;   // s, the same where the course map has such a prop
constexpr double FORGOTTEN = 15.0;  // s, for what was not confirmed in time
constexpr int VOTES = 3;            // for what a picture shows, before sub_vision says it
constexpr double NOISE = 0.004;     // m
// From a crate's rim down to the picture in it, m.
const double CRATE_DEPTH = game_number("props.bins.crates.0.rim") - game_number("props.bins.crates.0.picture");

constexpr std::array CRATES = {"bin_SURVEY_1", "bin_SURVEY_2", "bin_SEARCH_1", "bin_SEARCH_2"};

bool is_crate(const std::string &name) { return name.starts_with("bin_"); }

double square(const double x) { return x * x; }

}  // namespace

Prop make_prop(const std::string &name, const Place &place, const unsigned times_seen, const unsigned id) {
    Prop prop;
    prop.header.frame_id = "marlin_v3/odom";
    prop.name = name;
    prop.id = times_seen > 0 ? id : 0;
    prop.pose.pose.position.x = place.x;
    prop.pose.pose.position.y = place.y;
    prop.pose.pose.position.z = place.z;
    prop.pose.pose.orientation.z = std::sin(place.yaw / 2.0);
    prop.pose.pose.orientation.w = std::cos(place.yaw / 2.0);
    prop.times_seen = times_seen;
    return prop;
}

void add_label(Prop &prop, const std::string &key, const std::string &value) {
    prop.labels.emplace_back();
    prop.labels.back().key = key;
    prop.labels.back().value = value;
}

Vision::Vision(const Scenario &scenario, const Props &props, const Props &drawn, const Hull &hull, const double bearing,
               Dice &dice)
    : scenario_(scenario),
      props_(props),
      hull_(hull),
      dice_(dice),
      bearing_(bearing),
      octagon_is_next_(scenario.next_octagon) {
    // Of all that is there a course map has these, each `map_error` off.
    for (const auto &[name, place] : drawn) {
        for (const char *kind : {"gate", "path_", "slalom_", "bin_", "torpedo_board", "octagon", "table"}) {
            if (scenario.map_error >= 0.0 && name.starts_with(kind)) {
                const double angle = 2.3 * static_cast<double>(name.size()) + static_cast<double>(name.back());
                map_[name] = place;
                map_[name].x += scenario.map_error * std::cos(angle);
                map_[name].y += scenario.map_error * std::sin(angle);
            }
        }
    }
    const Place &gate = props.at("gate");
    for (const auto &[name, place] : scenario.ghosts) {
        ghosts_[name] = from_frame({gate.x, gate.y, gate.yaw}, place);
    }
    if (octagon_is_next_) {
        tracks_["octagon"] = {20, hull.to_odom(from_frame(gate, {13.4, -8.7})), 0.1, ++last_id_};
    }
}

std::vector<Prop> Vision::look(const double time) {
    time_ = time;
    look_ahead();
    look_below();

    std::vector<Prop> message;
    std::erase_if(ghosts_, [this](const auto &ghost) {
        const Place off = to_frame(hull_.pose, ghost.second);
        return std::hypot(off.x - 0.7, off.y) < 1.4 || known(ghost.first);  // looked at, or better known
    });
    for (const auto &[name, place] : ghosts_) {
        message.push_back(make_prop(name, hull_.to_odom(place), 10, 1000));
    }
    std::erase_if(tracks_, [this](const auto &entry) {
        const Track &track = entry.second;
        return track.times_seen < CONFIRMED && (track.lost || time_ - track.last > FORGOTTEN);
    });
    int rows = 0;
    for (const auto &[name, track] : tracks_) {
        if (!known(name)) {
            continue;
        }
        // Without a map the rows are numbered as they are met, those that were seen.
        const bool renumbered = name.starts_with("slalom_") && scenario_.map_error < 0.0;
        Prop prop = make_prop(renumbered ? "slalom_" + std::to_string(++rows) : called(name), track.odom,
                              track.times_seen, track.id);
        prop.pose.covariance[0] = prop.pose.covariance[7] = square(track.sigma);
        if (is_crate(name) && told_apart()) {
            add_label(prop, "which", "known");
        }
        if (name == "gate" && panels_read_ >= VOTES) {
            add_label(prop, "left_panel", scenario_.swapped ? "SEARCH" : "SURVEY");
            add_label(prop, "right_panel", scenario_.swapped ? "SURVEY" : "SEARCH");
        }
        message.push_back(prop);
    }
    if (const auto crate = possible_crate()) {
        message.push_back(*crate);
    }
    lay_map(message);
    return message;
}

void Vision::forget(const std::string &prefix) {
    std::erase_if(tracks_, [&](const auto &track) { return track.first.starts_with(prefix); });
}

// What may be a crate, as long as none is known.
std::optional<Prop> Vision::possible_crate() const {
    const std::pair<const std::string, Track> *best = nullptr;
    const auto rank = [](const Track &track) { return std::pair(track.times_seen, track.last); };
    for (const auto &entry : tracks_) {
        if (is_crate(entry.first) && entry.second.times_seen > 0 &&
            (best == nullptr || rank(entry.second) > rank(best->second))) {
            best = &entry;
        }
    }
    if (best == nullptr || known(best->first)) {
        return std::nullopt;
    }
    return make_prop("maybe_bin", best->second.odom, best->second.times_seen, best->second.id);
}

// The map's props that were not seen, as sub_vision places them: turned and shifted to fit those that were best. Until
// the gate is seen itself, the start and the bearing typed in are one of those.
void Vision::lay_map(std::vector<Prop> &message) {
    constexpr double YAW_SIGMA = 0.15;  // rad, of the map's yaws, and of a vehicle that was pointed by hand
    from_start_ += std::hypot(hull_.estimate.x, hull_.estimate.y) * LOOK;
    if (map_.empty() || !(known("gate") || scenario_.heading_known)) {
        return;  // nothing to place, or nowhere
    }
    struct Anchor {
        Place map, odom;
        double weight, yaw_weight;
    };
    const double map_variance = square(scenario_.map_sigma);
    std::vector<Anchor> anchors;
    for (const auto &[name, on_map] : map_) {
        if (known(called(name))) {
            const Track &track = tracks_.at(called(name));
            const double variance = (name == "gate" ? 0.0 : map_variance) + square(track.sigma);
            anchors.push_back({on_map, track.odom, 1.0 / variance, 1.0 / square(YAW_SIGMA)});
        }
    }
    if (!known("gate")) {
        // Where the start was becomes less sure, as in sub_vision's drift.py: by the gyro, the DVL and what comes and
        // goes.
        const double drifted = std::hypot(1.7e-4 * from_start_, 0.012 * std::hypot(hull_.estimate.x, hull_.estimate.y),
                                          0.015 * std::sqrt(time_));
        anchors.push_back({{}, {0.0, 0.0, bearing_}, 1.0 / (map_variance + square(drifted)), 1.0 / square(YAW_SIGMA)});
    }

    double weight = 0.0;
    Place there, here;  // the anchors' middle, on the map and in odom
    for (const Anchor &anchor : anchors) {
        weight += anchor.weight;
        there.x += anchor.weight * anchor.map.x;
        there.y += anchor.weight * anchor.map.y;
        here.x += anchor.weight * anchor.odom.x;
        here.y += anchor.weight * anchor.odom.y;
    }
    there = {there.x / weight, there.y / weight};
    here = {here.x / weight, here.y / weight};
    double along = 0.0, across = 0.0, stiff = 0.0;
    for (const Anchor &anchor : anchors) {
        const Place from = to_frame(there, anchor.map), to = to_frame(here, anchor.odom);
        const double turn = anchor.odom.yaw - anchor.map.yaw;
        along += anchor.weight * (from.x * to.x + from.y * to.y) + anchor.yaw_weight * std::cos(turn);
        across += anchor.weight * (from.x * to.y - from.y * to.x) + anchor.yaw_weight * std::sin(turn);
        stiff += anchor.weight * (square(from.x) + square(from.y)) + anchor.yaw_weight;
    }
    here.yaw = std::atan2(across, along);

    // What was seen further from its place than the map admits to says the same of all the rest.
    double misses = 0.0;
    int seen = 0;
    for (const auto &[name, on_map] : map_) {
        if (name != "gate" && known(called(name))) {
            const Place expected = from_frame(here, to_frame(there, on_map));
            misses += square(distance_between(expected, tracks_.at(called(name)).odom)) / map_variance;
            ++seen;
        }
    }
    const double worse = std::max(1.0, misses / std::max(1, seen));

    // The crates hang on one frame: one that is seen tells where the others are.
    const std::string *crate = nullptr;
    for (const auto &[name, on_map] : map_) {
        if (is_crate(name) && known(name) && (crate == nullptr || tracks_.at(name).sigma < tracks_.at(*crate).sigma)) {
            crate = &name;
        }
    }
    for (const auto &[name, on_map] : map_) {
        Place odom = placed_[name] = from_frame(here, to_frame(there, on_map));
        if (known(called(name))) {
            continue;
        }
        double variance = worse * (map_variance + 1.0 / weight);
        double shift_x = here.y - odom.y, shift_y = odom.x - here.x;  // by a turn of the map, m/rad
        if (crate != nullptr && is_crate(name)) {
            const Track &neighbour = tracks_.at(*crate);
            odom = from_frame(neighbour.odom, to_frame(map_.at(called(*crate)), on_map));
            variance = square(neighbour.sigma) + square(0.1);
            shift_x = shift_y = 0.0;
        }
        Prop prop = make_prop(name, odom, 0);
        auto &covariance = prop.pose.covariance;
        covariance[0] = variance + worse * square(shift_x) / stiff;
        covariance[7] = variance + worse * square(shift_y) / stiff;
        covariance[1] = covariance[6] = worse * shift_x * shift_y / stiff;
        message.push_back(prop);
    }
}

bool Vision::visible(const std::string &name) const {
    const auto is = [&](const auto &prefix) { return name.starts_with(prefix); };
    const auto too_early = [&](const auto &entry) { return is(entry.first) && time_ < entry.second; };
    const auto too_late = [&](const auto &entry) { return is(entry.first) && time_ > entry.second; };
    return std::ranges::none_of(scenario_.unseen, is) && std::ranges::none_of(overlooked, is) &&
           std::ranges::none_of(scenario_.late, too_early) && std::ranges::none_of(scenario_.gone, too_late);
}

// Whether it is in this look, being in view.
bool Vision::recognized(const std::string &name) {
    double recall = 1.0;
    // The longer of two that begin the same way comes later.
    for (const auto &[prefix, chance] : scenario_.recall) {
        recall = name.starts_with(prefix) ? chance : recall;
    }
    const bool found = visible(name) && dice_.chance(recall);
    // Of the gate there is hardly ever all in the picture, and only then it would have to be found.
    if (const auto track = tracks_.find(name); !found && track != tracks_.end() && name != "gate") {
        const double patience = expected(name, track->second) ? PATIENCE : LOST_AFTER;
        track->second.unseen = std::min(1.0, track->second.unseen + LOOK / patience);
        track->second.lost = track->second.lost || track->second.unseen >= 1.0;
    }
    return found;
}

// Whether the course map has it, or what it is on, about where it is seen.
bool Vision::expected(const std::string &name, const Track &track) const {
    const auto is = [&](const char *kind) { return name.starts_with(kind); };
    const bool on_table = is("object_") || is("basket_");
    const auto place = placed_.find(is("image_")     ? "octagon"
                                    : is("opening_") ? "torpedo_board"
                                    : on_table       ? "table"
                                                     : name);
    const double around = is("image_") ? 1.4 : on_table ? 0.6 : 0.0;  // m
    return place != placed_.end() && distance_between(track.odom, place->second) < 1.5 + around;
}

bool Vision::known(const std::string &name) const {
    const auto track = tracks_.find(name);
    return track != tracks_.end() && track->second.times_seen >= CONFIRMED && !track->second.lost;
}

// From two crates on it is clear which is which.
bool Vision::told_apart() const {
    return std::ranges::count_if(tracks_, [](const auto &entry) {
               return is_crate(entry.first) && entry.second.times_seen > 1 && !entry.second.lost;
           }) > 1;
}

// What sub_vision calls it. Called so, that one is the first again.
std::string Vision::called(const std::string &name) const {
    if (!scenario_.misnamed || !is_crate(name) || told_apart()) {
        return name;
    }
    return name.substr(0, name.size() - 1) + (name.ends_with('1') ? "2" : "1");
}

// The distance to a point that is in the front camera's view, m.
std::optional<double> Vision::ahead(const Place &point) const {
    const Place at = to_frame(hull_.pose, point);
    const double x = at.x - 0.33, z = at.z - 0.166;
    const bool in_view = x > 0.3 && std::fabs(at.y) < x * std::tan(0.614) && std::fabs(z) < x * std::tan(0.377);
    return in_view ? std::optional(std::hypot(x, at.y, z)) : std::nullopt;
}

// And in the down camera's.
std::optional<double> Vision::below(const Place &point) const {
    const Place at = to_frame(hull_.pose, point);
    const double depth = -(at.z + 0.12);
    const bool in_view = depth > 0.15 && std::fabs(at.x + 0.22841) < depth * std::tan(0.5) - 0.05 &&
                         std::fabs(at.y - 0.078914) < depth * std::tan(0.6) - 0.05;
    return in_view ? std::optional(depth) : std::nullopt;
}

// Where the cameras have a thing, being turned on their mounts, not as long as they say, and late.
Place Vision::pictured(const Place &truth) const {
    const auto &[roll, pitch, yaw] = scenario_.errors.cameras;
    const Place at = to_frame(hull_.pose, truth);
    const double longer = 1.0 + scenario_.errors.focal;
    const double turned = yaw + scenario_.errors.late * hull_.velocity.yaw;
    Place seen = from_frame(
        hull_.pose, {longer * (at.x - turned * at.y + pitch * at.z), longer * (at.y + turned * at.x - roll * at.z),
                     at.yaw + turned, longer * (at.z + roll * at.y - pitch * at.x)});
    seen.x += scenario_.errors.late * hull_.velocity.x;
    seen.y += scenario_.errors.late * hull_.velocity.y;
    return seen;
}

// Off by a constant part of the distance, plus a little noise, which the track averages out.
void Vision::measure(const std::string &name, const double distance, const double relative, const double turned) {
    Place seen = pictured(props_.at(name));
    Track &track = tracks_[name];
    ++track.times_seen;
    track.last = time_;
    track.unseen = std::max(0.0, track.unseen - 3.0 * LOOK / LOST_AFTER);
    track.lost = track.lost && track.unseen > 0.0;
    track.id = track.id != 0 ? track.id : ++last_id_;
    const double angle = 1.7 * static_cast<double>(name.size()) + track.id;
    seen.x += relative * distance * std::cos(angle) + dice_.normal(NOISE);
    seen.y += relative * distance * std::sin(angle) + dice_.normal(NOISE);
    seen.z +=
        0.3 * relative * distance + dice_.normal(NOISE) + (name.starts_with("object_") ? scenario_.too_high : 0.0);
    seen.yaw += turned + 0.02 * std::sin(angle);
    const Place measured = hull_.to_odom(seen);
    const double weight = std::max(0.1, 1.0 / track.times_seen);
    track.odom.x += weight * (measured.x - track.odom.x);
    track.odom.y += weight * (measured.y - track.odom.y);
    track.odom.z += weight * (measured.z - track.odom.z);
    track.odom.yaw += weight * wrap(measured.yaw - track.odom.yaw);
    track.sigma = 0.01 + relative * distance;
}

// From one picture alone nobody knows how far to the side of it the middle is.
void Vision::measure_octagon() {
    if (std::exchange(octagon_is_next_, false)) {
        tracks_.erase("octagon");
    }
    const auto pictures = std::ranges::count_if(tracks_, [](const auto &track) {
        return track.first.starts_with("image_") && track.second.times_seen >= CONFIRMED;
    });
    const bool sure = pictures > 1 || tracks_.contains("table");
    Track &track = tracks_["octagon"];
    ++track.times_seen;
    track.last = time_;
    track.id = track.id != 0 ? track.id : ++last_id_;
    Place seen = pictured(props_.at("octagon"));
    seen.x += sure ? 0.05 : 0.3;
    seen.y -= sure ? 0.05 : 0.3;
    track.odom = hull_.to_odom(seen);
    track.sigma = sure ? 0.1 : 0.6;
}

void Vision::look_ahead() {
    const Place &gate = props_.at("gate");
    Place middle = gate;
    middle.z -= 0.5;
    if (const auto distance = ahead(middle); distance && *distance < scenario_.clarity * scenario_.gate_range) {
        if (recognized("gate")) {
            measure("gate", *distance);
        }
        // The back is blank.
        const bool legible = scenario_.panels && *distance < 4.5 && to_frame(gate, hull_.pose).x < 0.0;
        panels_read_ += legible && recognized("panel") ? 1 : 0;
    }
    for (const auto &[name, place] : props_) {
        const auto distance = ahead(place);
        if (!distance) {
            continue;
        }
        const double facing = std::cos(std::atan2(place.y - hull_.pose.y, place.x - hull_.pose.x) - place.yaw);
        if (name.starts_with("slalom_") && *distance < scenario_.clarity * 5.5) {
            if (recognized(name)) {
                measure(name, *distance);
            }
        } else if (name.starts_with("path_") && *distance < scenario_.clarity * 4.0) {
            if (recognized(name)) {
                measure(name, *distance, 0.02, 0.25);  // from so flat an angle nobody can tell its direction
            }
        } else if (name == "torpedo_board" && facing > 0.4 && *distance < scenario_.clarity * 7.0) {
            look_at_board(*distance, facing);
        } else if (name.starts_with("image_") && facing > 0.4 && *distance < scenario_.clarity * 6.0 &&
                   recognized(name)) {
            measure(name, *distance);
            if (visible("octagon")) {
                measure_octagon();
            }
        }
    }
}

// Its openings tell where it is as well, and the pictures beside them whose they are.
void Vision::look_at_board(const double distance, const double facing) {
    std::vector<std::string> openings;
    for (const char *opening :
         {"opening_SURVEY_large", "opening_SURVEY_small", "opening_SEARCH_large", "opening_SEARCH_small"}) {
        if (distance < 3.0 && facing > 0.7 && recognized(opening)) {
            openings.emplace_back(opening);
        }
    }
    prints_read_ += scenario_.board_read && !openings.empty() && recognized("print") ? 1 : 0;
    if (recognized("torpedo_board") || !openings.empty()) {
        measure("torpedo_board", distance);
    }
    if (prints_read_ >= VOTES) {
        for (const std::string &opening : openings) {
            measure(opening, distance, 0.008);
        }
    }
}

void Vision::look_below() {
    std::set<std::string> crates;
    double deepest = 0.0;
    for (const auto &[name, place] : props_) {
        const auto is = [&name = name](const char *kind) { return name.starts_with(kind); };
        Place picture = place;
        picture.z -= is_crate(name) ? CRATE_DEPTH : 0.0;
        const auto depth = below(picture);
        const bool to_be_seen = is("path_") || is("basket_") || is("table") || is_crate(name) ||
                                (is("object_") && name != held && place.z > -1.9);
        if (!depth || !to_be_seen || !recognized(name)) {
            continue;
        }
        measure(name, *depth);
        if (name == "table" && visible("octagon")) {
            measure_octagon();  // which stands over it
        } else if (is_crate(name)) {
            crates.insert(name);
            deepest = *depth;
        }
    }
    // Two crates give away the others.
    for (const char *name : CRATES) {
        if (crates.size() >= 2 && !crates.contains(name) && visible(name)) {
            measure(name, deepest, 0.05);
        }
    }
}
