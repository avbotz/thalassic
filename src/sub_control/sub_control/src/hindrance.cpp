#include "sub_control/hindrance.hpp"

#include <algorithm>
#include <cmath>

namespace sub_control {

namespace {

constexpr double LEAST_PULL = 0.2;  // [m/s]
constexpr double HELD_SHARE = 0.25;
constexpr double HELD_AFTER = 1.0;     // [s]
constexpr double SILENT_AFTER = 0.6;   // [s]
constexpr double PUSHED_ASIDE = 0.12;  // [rad]
constexpr double TURN_RATE = 0.05;     // [rad/s]
constexpr double SETTLES_IN = 2.0;     // [s]

}

void Hindrance::measured(double time, double speed, const Eigen::Vector2d& pull) {
    heard_ = time;
    if (pull.norm() < LEAST_PULL || speed > HELD_SHARE * pull.norm()) {
        stuck_since_ = NEVER;
        held_pull_.reset();
        return;
    }
    stuck_since_ = std::min(stuck_since_, time);
    if (time - stuck_since_ >= HELD_AFTER) {
        held_pull_ = pull;
    }
}

void Hindrance::update(double now, const Eigen::Vector2d& pull, double heading_error, double turn_rate) {
    heard_ = std::min(heard_, now);
    const bool pulled_back = held_pull_ && pull.dot(*held_pull_) < 0.0;
    if (pulled_back || std::abs(turn_rate) > TURN_RATE) {
        turned_at_ = now;
    }
    const bool stuck_before_silence = stuck_since_ < heard_;
    const bool pushed_aside = now - turned_at_ > SETTLES_IN && std::abs(heading_error) > PUSHED_ASIDE;
    if (pulled_back) {
        held_pull_.reset();
        stuck_since_ = NEVER;
    } else if (!held_pull_ && silent(now) && pull.norm() >= LEAST_PULL && (stuck_before_silence || pushed_aside)) {
        held_pull_ = pull;
    }
    holds_ = held_pull_.has_value();
}

bool Hindrance::silent(double now) const { return now - heard_ > SILENT_AFTER; }

}
