#pragma once

// A course and a vehicle to fly whole missions with, in place of the simulator: a mission takes a second. The hull goes
// where it is told to, sub_vision says what the cameras would show it, and a referee keeps the score by the handbook.
// Free of ROS but for its messages.

#include <optional>
#include <string>
#include <vector>

#include "hull.hpp"
#include "referee.hpp"
#include "scenario.hpp"
#include "vision.hpp"

class Course {
   public:
    explicit Course(const Scenario &scenario);
    Course(const Course &) = delete;  // its parts know each other

    // The next Hull::DT of the run.
    void step();
    // A servo's driver: whether it does it. For torpedo_0, marker_1 or the grabber.
    bool move_servo(const std::string &payload, bool open);

    const Scenario scenario;
    double time = 0.0;  // s of the run
    Dice dice;
    Props props;  // where things really are
    Hull hull;
    const double bearing;  // rad: the gate's from the heading at the release, as the crew sees it and types it in
    Vision vision;
    Referee referee;

    // What sub_vision said, if it was its turn in the last step.
    std::optional<std::vector<Prop>> seen;

   private:
    double gap_ends_ = 0.0;  // s, of the DVL's
    int steps_ = 0;
};
