#pragma once

#include <chrono>
#include <optional>

#include "sub_serial_drivers/maritime_protocol.hpp"

namespace sub_serial_drivers {

struct BoardStep {
    bool restarted;
    std::chrono::nanoseconds silence;
};
BoardStep board_step(const maritime::State& last, const maritime::State& next, std::chrono::nanoseconds elapsed,
                     bool reconnected);

// A long silence may hide a kill and its release, so it counts as a kill until the switch is used again.
// After a kill, thrust needs a stop first, which shows that the sender knows of it.
class KillWatch {
   public:
    bool update(const maritime::State& state, std::chrono::nanoseconds silence);
    void commander_stopped() { answered_ |= killed_; }

    bool killed() const { return killed_; }
    bool allows_thrust() const { return !killed_ && answered_; }
    std::optional<std::chrono::duration<double>> missed() const { return missed_; }

   private:
    bool killed_{false};
    bool answered_{true};
    std::optional<std::chrono::duration<double>> missed_;
};

}
