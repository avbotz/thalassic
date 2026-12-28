#pragma once

// Flies whole missions in place of the simulator, in about a second each. Free of ROS but for its messages.

#include <optional>
#include <string>
#include <vector>

#include "hull.hpp"
#include "referee.hpp"
#include "scenario.hpp"
#include "vision.hpp"

class Course {
   public:
    explicit Course(const Scenario& scenario);
    Course(const Course&) = delete;

    void step();
    // False if it is jammed. For torpedo_0, marker_1 or grabber.
    bool move_servo(const std::string& payload, bool open);

    const Scenario scenario;
    double time = 0.0;  // [s]
    Dice dice;
    Props props;
    Hull hull;
    const double bearing;  // [rad]
    Vision vision;
    Referee referee;

    std::optional<std::vector<Prop>> seen;

   private:
    double gap_ends_ = 0.0;  // [s]
    int steps_ = 0;
};
