#include "sub_mission/route.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>

namespace sub_mission {

namespace {

constexpr double UNREACHED = std::numeric_limits<double>::infinity();
constexpr int CORNERS = 8;
// Beyond the berth: the next leg is clear before the vehicle is quite at the corner.
constexpr double MARGIN = 0.15;  // [m]
constexpr double LEEWAY = 0.1;   // [m]
constexpr double SLACK = 1e-6;   // [m]

// Every obstacle has its berth, less `leeway` [m], or is no closer than at the leg's nearer end.
bool is_clear(const Point& a, const Point& b, const std::vector<Obstacle>& obstacles, const double leeway) {
    const Point along = {b.x - a.x, b.y - a.y};
    const double square = along.x * along.x + along.y * along.y;
    return std::ranges::all_of(obstacles, [&](const Obstacle& obstacle) {
        const double part =
            square > 0.0 ? ((obstacle.at.x - a.x) * along.x + (obstacle.at.y - a.y) * along.y) / square : 0.0;
        const bool closest_at_an_end = part <= 0.0 || part >= 1.0;
        const double nearest = distance(obstacle.at, {a.x + part * along.x, a.y + part * along.y});
        return closest_at_an_end ||
               nearest >= std::min({obstacle.berth, distance(obstacle.at, a), distance(obstacle.at, b)}) - leeway;
    });
}

std::vector<Point> corners(const std::vector<Obstacle>& obstacles) {
    std::vector<Point> corners;
    for (const Obstacle& obstacle : obstacles) {
        const double out = (obstacle.berth + MARGIN) / std::cos(M_PI / CORNERS);
        for (int i = 0; i < CORNERS; ++i) {
            const double angle = 2.0 * M_PI * i / CORNERS;
            const Point corner = {obstacle.at.x + out * std::cos(angle), obstacle.at.y + out * std::sin(angle)};
            if (std::ranges::all_of(obstacles,
                                    [&](const Obstacle& other) { return distance(other.at, corner) >= other.berth; })) {
                corners.push_back(corner);
            }
        }
    }
    return corners;
}

// Dijkstra's
std::vector<Point> shortest_way(const std::vector<Point>& points, const std::vector<Obstacle>& obstacles) {
    std::vector<double> length(points.size(), UNREACHED);
    std::vector<std::size_t> before(points.size(), 0);
    std::vector<bool> done(points.size(), false);
    length[0] = 0.0;
    while (!done[1]) {
        std::size_t here = 0;
        double shortest = UNREACHED;
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (!done[i] && length[i] < shortest) {
                here = i;
                shortest = length[i];
            }
        }
        if (shortest == UNREACHED) {
            return {};
        }
        done[here] = true;
        for (std::size_t next = 1; next < points.size(); ++next) {
            const double through = shortest + distance(points[here], points[next]);
            if (!done[next] && through < length[next] &&
                is_clear(points[here], points[next], obstacles, here == 0 ? LEEWAY : SLACK)) {
                length[next] = through;
                before[next] = here;
            }
        }
    }
    std::vector<Point> way;
    for (std::size_t at = 1; at != 0; at = before[at]) {
        way.push_back(points[at]);
    }
    std::ranges::reverse(way);
    return way;
}

}

double distance(const Point& a, const Point& b) { return std::hypot(b.x - a.x, b.y - a.y); }

double length(Point from, const std::vector<Point>& way) {
    double sum = 0.0;
    for (const Point& corner : way) {
        sum += distance(from, corner);
        from = corner;
    }
    return sum;
}

std::vector<Point> route(const Point& from, const Point& to, const std::vector<Obstacle>& all) {
    std::vector<Obstacle> obstacles = all;
    std::erase_if(obstacles, [&](const Obstacle& one) {
        return std::min(distance(one.at, from), distance(one.at, to)) < one.radius;
    });
    if (is_clear(from, to, obstacles, LEEWAY)) {
        return {to};
    }
    std::vector<Point> points = {from, to};
    std::ranges::copy(corners(obstacles), std::back_inserter(points));
    return shortest_way(points, obstacles);
}

}
