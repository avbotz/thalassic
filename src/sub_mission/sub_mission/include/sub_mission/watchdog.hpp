#pragma once

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <thread>

#include "rclcpp/logging.hpp"

namespace sub_mission {

class Watchdog {
   public:
    explicit Watchdog(const std::chrono::milliseconds patience)
        : thread_([this, patience](const std::stop_token& stop) { watch(stop, patience); }) {}

    void feed() { fed_ = true; }

   private:
    void watch(const std::stop_token& stop, const std::chrono::milliseconds patience) {
        // Not by a clock: a computer that stood still is no reason.
        constexpr std::chrono::milliseconds STEP{100};
        for (auto hungry = STEP; !stop.stop_requested(); hungry += STEP) {
            std::this_thread::sleep_for(STEP);
            hungry = fed_.exchange(false) ? std::chrono::milliseconds(0) : hungry;
            if (hungry > patience) {
                RCLCPP_FATAL(rclcpp::get_logger("sub_mission"), "Hangs: ending the process.");
                std::abort();
            }
        }
    }

    std::atomic<bool> fed_{true};
    std::jthread thread_;  // last, as it uses the above
};

}
