#pragma once

#include <optional>

#include "sub_serial_drivers/maritime_protocol.hpp"

namespace sub_serial_drivers {

// Depth from where the sensor is afloat, though the board takes a new zero wherever it starts or is released.
class DepthZero {
   public:
    DepthZero() = default;
    explicit DepthZero(double zero) : zero_(zero) {}

    void board_restarted(bool long_ago);
    double correct(const maritime::State& state, bool released);

    double zero() const { return zero_; }
    std::optional<double> depth() const { return depth_; }

   private:
    double zero_{0.0};
    bool unsure_{false};
    std::optional<double> depth_;
};

}
