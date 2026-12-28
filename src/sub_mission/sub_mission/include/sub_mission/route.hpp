#pragma once

#include <vector>

namespace sub_mission {

struct Point {
    double x = 0.0;
    double y = 0.0;
    bool operator==(const Point&) const = default;
};

struct Obstacle {
    Point at;
    double radius = 0.0;  // [m]
    double berth = 0.0;
};

// The corners of the shortest way that keeps every berth, the last one `to`; empty if there is none.
// An obstacle that either end is on top of does not count, and from inside a berth the way leads out.
std::vector<Point> route(const Point& from, const Point& to, const std::vector<Obstacle>& obstacles);

double distance(const Point& a, const Point& b);
double length(Point from, const std::vector<Point>& way);

}
