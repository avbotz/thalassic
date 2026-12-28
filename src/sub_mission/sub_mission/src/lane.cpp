#include "sub_mission/lane.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <string>
#include <utility>

namespace sub_mission {

namespace {

constexpr double LEAST_VARIANCE = 0.05 * 0.05;  // [m²]
constexpr double CONTACT_SIGMA = 0.4;           // [m]
constexpr double HULL_HALF_WIDTH = 0.3;         // [m]

// In the frame of the gate's estimate: x through it, y to its left.
struct Bump {
    Point at;
    Point from;
    bool may_be_the_wall;
};

struct Pole {
    Point at;
    double sigma;  // [m]
    bool shifts;
};

struct Place {
    Point at;
    double weight;
};

struct Spread {
    double xx, yy, xy;  // [m²]
    // m, one sigma to the left, given how far on the gate is.
    double besides() const { return std::sqrt(std::max(yy - xy * xy / xx, LEAST_VARIANCE)); }
};

Spread spread_of(const Prop& gate, const double yaw) {
    const auto& odom = gate.pose.covariance;  // x, y, z, roll, pitch, yaw, by rows
    const double c = std::cos(yaw), s = std::sin(yaw);
    return {c * c * odom[0] + 2.0 * c * s * odom[1] + s * s * odom[7] + LEAST_VARIANCE,
            s * s * odom[0] - 2.0 * c * s * odom[1] + c * c * odom[7] + LEAST_VARIANCE,
            c * s * (odom[7] - odom[0]) + (c * c - s * s) * odom[1]};
}

Point from_gate(const Pose& gate, const Point& point) {
    const Pose there = into(gate, {point.x, point.y, 0.0, 0.0, 0.0, 0.0});
    return {there[X], there[Y]};
}

std::vector<Point> from_gate(const Pose& gate, const std::vector<Point>& points) {
    std::vector<Point> there;
    std::ranges::transform(points, std::back_inserter(there), [&](const Point& p) { return from_gate(gate, p); });
    return there;
}

std::vector<Pole> poles_around(const Pose& gate, const Surroundings& surroundings) {
    constexpr double MAPPED = 0.4;  // m, one sigma between two props of the course map
    std::vector<Pole> poles;
    for (const Solid& solid : surroundings.solids()) {
        for (const std::string& name : surroundings.prop_names()) {
            const Prop* known = matches(solid.prop, name) ? surroundings.prop(name) : nullptr;
            const bool divider = name == "gate" && solid.left == 0.0;  // the vehicle goes under it
            if (known == nullptr || divider) {
                continue;
            }
            const Pose at = into(gate, out_of(origin(*known), {0.0, solid.left, 0.0, 0.0, 0.0, 0.0}));
            const bool seen = known->id != 0;
            const double own = name == "gate" ? 0.0 : seen ? sigma(*known) : MAPPED;
            poles.push_back({{at[X], at[Y]}, std::hypot(CONTACT_SIGMA, own), name == "gate" || !seen});
        }
    }
    return poles;
}

bool is_outside(const std::vector<Point>& course, const Point& there) {
    constexpr double MARGIN = 1.0;  // [m]
    for (double way = 0.0; way < 2.0 * M_PI; way += 0.2) {
        const auto out = [&](const Point& point) { return point.x * std::cos(way) + point.y * std::sin(way); };
        if (std::ranges::all_of(course, [&](const Point& point) { return out(point) < out(there) - MARGIN; })) {
            return true;
        }
    }
    return false;
}

std::vector<Bump> bumps_on(const std::vector<Point>& way, const std::vector<Point>& stuck,
                           const std::vector<Point>& course) {
    std::vector<Bump> bumps;
    for (const Point& there : stuck) {
        const bool is_new =
            std::ranges::all_of(bumps, [&](const Bump& other) { return distance(there, other.at) > CONTACT_SIGMA; });
        if (!way.empty() && is_new) {
            const Point from = *std::ranges::min_element(way, {}, [&](const Point& p) { return distance(p, there); });
            bumps.push_back({there, from, is_outside(course, there)});
        }
    }
    return bumps;
}

// If the gate stands `off` [m] from its estimate, with legs `leg` [m] to either side.
double likelihood(const Bump& bump, const std::vector<Pole>& poles, const Point& off, const double leg) {
    constexpr double UNEXPLAINED = 0.1;
    const double length = std::max(distance(bump.from, bump.at), 0.01);
    const Point towards{(bump.at.x - bump.from.x) / length, (bump.at.y - bump.from.y) / length};
    const double beyond = (off.x - bump.at.x) * towards.x + (off.y - bump.at.y) * towards.y;
    double likely = UNEXPLAINED + (bump.may_be_the_wall && beyond < -leg * std::fabs(towards.y) ? 1.0 : 0.0);
    for (const Pole& pole : poles) {
        const Point at = pole.shifts ? Point{pole.at.x + off.x, pole.at.y + off.y} : pole.at;
        const double sigmas = distance(bump.at, at) / pole.sigma;
        likely += std::pow(CONTACT_SIGMA / pole.sigma, 2) * std::exp(-sigmas * sigmas / 2.0);
    }
    return likely;
}

std::vector<double> passes_at(const std::vector<Point>& way, const double x) {
    std::vector<double> passes;
    for (std::size_t i = 1; i < way.size(); ++i) {
        const Point &from = way[i - 1], &to = way[i];
        if (from.x < x && to.x >= x) {
            passes.push_back(from.y + (x - from.x) / (to.x - from.x) * (to.y - from.y));
        }
    }
    return passes;
}

Point best_next_pass(const std::vector<Place>& places, const std::vector<Bump>& bumps, const double leg) {
    constexpr double PASS_HALF_LENGTH = 1.5;  // [m]
    // 10 degrees off make 3.8 m from the farthest start of 2026, and the next gate was 11 m from ours.
    constexpr double FARTHEST_OFF = 4.5;
    constexpr std::size_t PLACES_STRIDE = 7;
    Point best{};
    double most = 0.0;
    for (std::size_t i = 0; i < places.size(); i += PLACES_STRIDE) {
        const Point& aim = places[i].at;
        double sum = 0.0;
        Point middle{};
        for (const auto& [at, weight] : places) {
            if (std::fabs(at.x - aim.x) < PASS_HALF_LENGTH && std::fabs(at.y - aim.y) < leg - HULL_HALF_WIDTH) {
                sum += weight;
                middle = {middle.x + weight * at.x, middle.y + weight * at.y};
            }
        }
        if (sum <= most) {
            continue;
        }
        middle = {middle.x / sum, middle.y / sum};
        const bool runs_into_it = std::ranges::any_of(bumps, [&](const Bump& bump) {
            return std::fabs(bump.at.x - middle.x) < PASS_HALF_LENGTH + HULL_HALF_WIDTH &&
                   std::fabs(bump.at.y - middle.y) < HULL_HALF_WIDTH + CONTACT_SIGMA;
        });
        if (std::hypot(middle.x, middle.y) < FARTHEST_OFF && !runs_into_it) {
            most = sum;
            best = middle;
        }
    }
    return best;
}

}

LaneGuess guess_lane(const Prop& gate, const Surroundings& surroundings, const double lane) {
    const Pose at = origin(gate);
    const double leg = 2.0 * lane;
    const std::vector<Point> way = from_gate(at, surroundings.way());
    const std::vector<Pole> poles = poles_around(at, surroundings);
    std::vector<Point> course = {from_gate(at, Point{0.0, 0.0})};
    std::ranges::transform(poles, std::back_inserter(course), &Pole::at);
    for (const std::string& name : surroundings.prop_names()) {
        const Pose there = origin(*surroundings.prop(name));
        course.push_back(from_gate(at, Point{there[X], there[Y]}));
    }
    const std::vector<Bump> bumps = bumps_on(way, from_gate(at, surroundings.bumps()), course);
    const Spread spread = spread_of(gate, at[YAW]);

    double all = 0.0, left = 0.0, right = 0.0;
    std::vector<Place> not_passed;
    for (double i = -2.95; i < 3.0; i += 0.1) {
        const double further = i * std::sqrt(spread.xx);
        const std::vector<double> passes = passes_at(way, further);
        for (double j = -2.95; j < 3.0; j += 0.1) {
            const double aside = spread.xy / spread.xx * further + j * spread.besides();
            double weight = std::exp(-(i * i + j * j) / 2.0);
            for (const Bump& bump : bumps) {
                weight *= likelihood(bump, poles, {further, aside}, leg);
            }
            all += weight;
            const auto first =
                std::ranges::find_if(passes, [&](const double pass) { return std::fabs(pass - aside) < leg; });
            if (first == passes.end()) {
                not_passed.push_back({{further, aside}, weight});
            } else {
                (*first > aside ? left : right) += weight;
            }
        }
    }
    const double through = left + right;
    return {.through = through / all,
            .left = through > 0.0 ? left / through : 0.5,
            .next = best_next_pass(not_passed, bumps, leg),
            .passes = passes_at(way, 0.0),
            .along = std::sqrt(spread.xx),
            .across = std::sqrt(spread.yy),
            .bumps = bumps.size()};
}

}
