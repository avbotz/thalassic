#pragma once

#include <cmath>
#include <numbers>

constexpr double PI = std::numbers::pi;
constexpr double DEG = PI / 180.0;

struct Place {
    double x = 0.0;    // [m]
    double y = 0.0;    // [m]
    double yaw = 0.0;  // [rad]
    double z = 0.0;    // [m]
};

inline double wrap(const double angle) { return std::remainder(angle, 2.0 * PI); }

inline Place from_frame(const Place& frame, const Place& local) {
    const double c = std::cos(frame.yaw), s = std::sin(frame.yaw);
    return {frame.x + c * local.x - s * local.y, frame.y + s * local.x + c * local.y, wrap(frame.yaw + local.yaw),
            frame.z + local.z};
}

inline Place to_frame(const Place& frame, const Place& place) {
    const double c = std::cos(frame.yaw), s = std::sin(frame.yaw);
    const double dx = place.x - frame.x, dy = place.y - frame.y;
    return {c * dx + s * dy, -s * dx + c * dy, wrap(place.yaw - frame.yaw), place.z - frame.z};
}

inline double distance_between(const Place& a, const Place& b) { return std::hypot(b.x - a.x, b.y - a.y); }
