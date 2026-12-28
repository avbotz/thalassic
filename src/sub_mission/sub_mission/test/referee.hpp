#pragma once

// Keeps the score by the 2026 handbook, sections 3.2, 3.4 and 4.2.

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
    double time = 0.0;  // [s]
};

// By 90 degrees; going back to the one before does not count.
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
    Referee(const Scenario& scenario, Props& props, const Hull& hull, Dice& dice);

    void judge(const Place& before, double time);
    void end();

    void drop_marker(int marker);
    void fire_torpedo(int torpedo);
    void move_gripper(bool open);

    double score() const;
    double time() const { return time_; }  // [s]
    double points(const std::string& prefix) const;
    std::string report() const;

    std::map<std::string, Award> awards;
    std::set<std::string> rows;
    std::string role;
    bool breached = false;
    std::string held;

   private:
    void award(const std::string& name, const std::string& what, double points);
    void judge_gate(const Place& before, double turn, bool under);
    void judge_slalom(const Place& before);
    void judge_octagon(double turn, bool under);

    const Scenario& scenario_;
    Props& props_;
    const Hull& hull_;
    Dice& dice_;

    double time_ = 0.0;  // [s]
    bool over_ = false;
    bool submerged_ = false;
    bool faced_gate_ = false;
    bool left_lane_;
    bool was_away_ = false;
    QuarterTurns style_;
    std::set<std::string> filled_;
    std::vector<std::string> shots_;
    std::set<std::string> in_baskets_;
    double turned_ = 0.0;                      // [rad]
    std::map<std::string, double> faced_for_;  // [s]
};
