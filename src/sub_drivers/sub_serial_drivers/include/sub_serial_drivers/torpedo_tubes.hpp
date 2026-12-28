#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>

namespace sub_serial_drivers {

// The one servo passes tube 0 on its way to tube 1: opening 1 with a torpedo in 0 lets go of both. Times in [ms].
class TorpedoTubes {
   public:
    bool may_open(int tube) const { return tube == 0 || !loaded_0_; }
    bool loaded_0() const { return loaded_0_; }
    void opened(std::uint32_t uptime_ms) {
        loaded_0_ = false;
        empty_since_ms_ = uptime_ms;
    }
    void closed(std::uint32_t uptime_ms) { empty_since_ms_ = uptime_ms; }
    void killed(std::uint32_t uptime_ms) {
        empty_since_ms_ = std::min(empty_since_ms_, uptime_ms);
        loaded_0_ |= uptime_ms - empty_since_ms_ >= RELOAD_MS;
    }

   private:
    static constexpr std::uint32_t RELOAD_MS = 10000;
    bool loaded_0_{false};
    std::uint32_t empty_since_ms_{0};
};

}
