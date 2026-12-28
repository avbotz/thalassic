#pragma once

#include <limits>
#include <optional>

#include <Eigen/Dense>

namespace sub_control {

// Tells by the DVL whether something holds the vehicle. `pull` [m/s] is in odom.
class Hindrance {
   public:
    void measured(double time, double speed, const Eigen::Vector2d& pull);
    void update(double now, const Eigen::Vector2d& pull, double heading_error, double turn_rate);

    bool holds() const { return holds_; }
    bool silent(double now) const;

   private:
    static constexpr double NEVER = std::numeric_limits<double>::infinity();
    double heard_{NEVER};
    double stuck_since_{NEVER};  // [s]
    double turned_at_{-NEVER};
    std::optional<Eigen::Vector2d> held_pull_;
    bool holds_{false};
};

}
