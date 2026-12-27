#pragma once

// sub_vision, as far as the mission can tell: what its networks recognize in the pictures of the two cameras, how well
// it knows where that is, and the course map laid over it.

#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <sub_vision_interfaces/msg/prop.hpp>

#include "hull.hpp"
#include "scenario.hpp"

using sub_vision_interfaces::msg::Prop;

Prop make_prop(const std::string &name, const Place &place, unsigned times_seen = 10, unsigned id = 1);
void add_label(Prop &prop, const std::string &key, const std::string &value);

class Dice {
   public:
    explicit Dice(const unsigned seed) : engine_(seed) {}

    bool chance(const double of) { return of >= 1.0 || std::uniform_real_distribution()(engine_) < of; }
    double within(const double limit) { return std::uniform_real_distribution(-limit, limit)(engine_); }
    double normal(const double sigma) { return sigma * normal_(engine_); }

   private:
    std::mt19937 engine_;
    std::normal_distribution<double> normal_;
};

class Vision {
   public:
    static constexpr double LOOK = 0.2;       // s, from one look of the networks to the next
    static constexpr unsigned CONFIRMED = 5;  // sightings, before which sub_vision says nothing of a thing

    // The map is of `drawn`; `bearing` is the gate's, as the crew typed it in.
    Vision(const Scenario &scenario, const Props &props, const Props &drawn, const Hull &hull, double bearing,
           Dice &dice);

    // Another look: all that sub_vision then says.
    std::vector<Prop> look(double time);

    // As a tracker does that has not seen something for a moment, or that it can no longer see.
    void forget(const std::string &prefix);

    std::set<std::string> overlooked;  // prefixes of what it does not see now
    std::string held;                  // the object in the gripper, which hides it

   private:
    struct Track {
        unsigned times_seen = 0;
        Place odom;
        double sigma = 0.5;  // m
        unsigned id = 0;
        double last = 0.0;    // s, when it was seen
        double unseen = 0.0;  // of the time that it takes to lose it: how much it was in view and not recognized
        bool lost = false;
    };

    void look_ahead();
    void look_at_board(double distance, double facing);
    void look_below();
    bool visible(const std::string &name) const;
    bool recognized(const std::string &name);
    bool expected(const std::string &name, const Track &track) const;
    bool known(const std::string &name) const;
    bool told_apart() const;
    std::string called(const std::string &name) const;
    std::optional<double> ahead(const Place &point) const;
    std::optional<double> below(const Place &point) const;
    Place pictured(const Place &truth) const;
    void measure(const std::string &name, double distance, double relative = 0.02, double turned = 0.0);
    void measure_octagon();
    std::optional<Prop> possible_crate() const;
    void lay_map(std::vector<Prop> &message);

    const Scenario &scenario_;
    const Props &props_;
    const Hull &hull_;
    Dice &dice_;
    const double bearing_;  // rad

    Props map_;     // what the course map has
    Props placed_;  // and where that is in odom
    Props ghosts_;
    std::map<std::string, Track> tracks_;
    unsigned last_id_ = 0;
    double time_ = 0.0;        // s
    double from_start_ = 0.0;  // m s: how far from there it has been, and for how long
    int panels_read_ = 0;
    int prints_read_ = 0;
    bool octagon_is_next_;  // the one it knows is the next course's
};
