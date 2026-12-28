#pragma once

#include <vector>

namespace sub_control {

// A Blue Robotics T200: commands in [-1, 1], forces [N] along the mounted +X, mirrored if `reversed` (left-hand).
class ThrusterCurve {
   public:
    explicit ThrusterCurve(double voltage);

    double force(double command, bool reversed) const;
    double command(double force, bool reversed) const;
    // [A] at 20 V, where a command draws the most.
    static double current(double command, bool reversed);

   private:
    double right_hand_command(double force) const;

    std::vector<double> forces_;
};

}
