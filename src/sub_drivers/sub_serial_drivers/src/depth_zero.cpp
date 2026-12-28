#include "sub_serial_drivers/depth_zero.hpp"

#include <cmath>
#include <utility>

namespace sub_serial_drivers {

void DepthZero::board_restarted(bool long_ago) {
    unsure_ = true;
    if (long_ago) {
        depth_.reset();
    }
}

double DepthZero::correct(const maritime::State& state, bool released) {
    const double raw = *state.depth;
    if (std::exchange(unsure_, false)) {
        // One that carries on kept its zero. Any other took one where it is, unless the smaller move says otherwise.
        const bool carries_on = state.esc_init && !state.killed;
        const bool moved_less_with_new = !depth_ || std::abs(raw) < std::abs(raw + zero_ - *depth_);
        if (!carries_on && moved_less_with_new) {
            zero_ = depth_.value_or(0.0);
        }
    } else if (released && zero_ > 0.0 && depth_) {
        zero_ = *depth_ - raw;
    }
    if (zero_ < maritime::SURFACE_BAND) {
        zero_ = 0.0;
    }
    depth_ = raw + zero_;
    return *depth_;
}

}
