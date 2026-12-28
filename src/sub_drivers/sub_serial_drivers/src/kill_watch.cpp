#include "sub_serial_drivers/kill_watch.hpp"

#include <algorithm>
#include <utility>

using namespace std::chrono_literals;

namespace sub_serial_drivers {

BoardStep board_step(const maritime::State& last, const maritime::State& next, std::chrono::nanoseconds elapsed,
                     bool reconnected) {
    const std::chrono::milliseconds uptime(next.uptime_ms);
    const std::chrono::milliseconds uptime_before(last.uptime_ms);
    // The uptime alone would not show a board that was out of touch for longer than it had been up.
    const bool restarted =
        uptime < uptime_before || (reconnected && uptime < uptime_before + elapsed - std::chrono::nanoseconds(1s));
    if (!restarted) {
        return {false, uptime - uptime_before};
    }
    return {true, std::max<std::chrono::nanoseconds>(elapsed - uptime, uptime)};
}

bool KillWatch::update(const maritime::State& state, std::chrono::nanoseconds silence) {
    const bool missed_now = silence >= maritime::ESC_INIT && !state.killed;
    if (missed_now) {
        missed_ = silence;
    } else if (state.killed) {
        missed_.reset();
    }
    const bool was_killed = std::exchange(killed_, state.killed || missed_);
    if (killed_ && !was_killed) {
        answered_ = false;
    }
    return missed_now;
}

}
