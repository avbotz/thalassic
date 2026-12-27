#pragma once

// Keeps the score of a run by the 2026 handbook (sections 3.2, 3.4 and 4.2): from where the vehicle really is, and from
// what its servos let go.

#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "hull.hpp"
#include "scenario.hpp"
#include "vision.hpp"

struct Award {
    std::string what;
    double points = 0.0;
    double time = 0.0;  // s
};

// Changes of heading by 90 degrees; going back to the one before does not count.
class QuarterTurns {
   public:
    void turn(double by);
    int count = 0;

   private:
    double angle_ = 0.0;
    int quarter_ = 0;
    std::optional<int> before_;
};

class Referee {
   public:
    Referee(const Scenario &scenario, Props &props, const Hull &hull, Dice &dice);

    // What has happened since the vehicle was at `before`.
    void judge(const Place &before, double time);
    // The run is over: by a breach, with the mission, or when its time is up.
    void end();

    // --- What the servos do, as they do it

    void drop_marker(int marker);
    void fire_torpedo(int torpedo);
    void move_gripper(bool open);

    // --- What came of it

    double score() const;
    double time() const { return time_; }            // s, until its end
    double points(const std::string &prefix) const;  // of all awards whose names begin so
    std::string report() const;

    std::map<std::string, Award> awards;
    std::set<std::string> rows;  // passed, by either gap
    std::string role;            // of the lane of the gate that was passed; empty before that
    bool breached = false;       // outside the octagon
    std::string held;            // the object in the gripper

   private:
    void award(const std::string &name, const std::string &what, double points);
    void judge_gate(const Place &before, double turn, bool under);
    void judge_slalom(const Place &before);
    void judge_octagon(double turn, bool under);

    const Scenario &scenario_;
    Props &props_;  // the objects are moved
    const Hull &hull_;
    Dice &dice_;

    double time_ = 0.0;  // s
    bool over_ = false;
    bool submerged_ = false;
    bool faced_gate_ = false;
    bool left_lane_;
    bool was_away_ = false;  // from the gate, since it was passed
    QuarterTurns style_;
    std::set<std::string> filled_;             // the role's own crates
    std::vector<std::string> shots_;           // through openings
    std::set<std::string> in_baskets_;         // objects
    double turned_ = 0.0;                      // rad, since the last of them
    std::map<std::string, double> faced_for_;  // s, of the octagon's pictures
};
