#pragma once

#include <vector>

namespace sub_mission {

// From above, m.
struct Point {
    double x = 0.0;
    double y = 0.0;
    bool operator==(const Point &) const = default;
};

// Something that stands in the water.
struct Obstacle {
    Point at;
    double radius = 0.0;  // m
    double berth = 0.0;   // to keep between its middle and the vehicle's, m
};

// The corners of the shortest way that gives every obstacle its berth, the last one `to`; none if there is no such way.
// What either end is on top of is no obstacle, and from closer to one than its berth the way leads away from it. The
// first leg may be 0.1 m closer to them, so that a vehicle that is not quite on its way need not look for another.
std::vector<Point> route(const Point &from, const Point &to, const std::vector<Obstacle> &obstacles);

double distance(const Point &a, const Point &b);
// Of a way from `from`, m.
double length(Point from, const std::vector<Point> &way);

}  // namespace sub_mission
