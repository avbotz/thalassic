#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace sub_serial_drivers {

// Protocol 4: 0x00, COBS(type, payload), 0x00. https://sw.avbotz.com/maritime/protocol/
namespace maritime {

constexpr int PROTOCOL = 4;
constexpr double COMMAND_WATCHDOG = 0.5;  // [s]
constexpr double STATE_RATE = 10.0;       // [Hz]
constexpr std::chrono::milliseconds ESC_INIT{3000};
constexpr double SURFACE_BAND = 0.3;  // [m]

constexpr int NUM_THRUSTERS = 8;
constexpr double MAX_COMMAND = 1.0;

constexpr std::uint8_t THRUSTERS = 0x01;
constexpr std::uint8_t TORPEDO = 0x02;
constexpr std::uint8_t DROPPER = 0x03;
constexpr std::uint8_t GRABBER = 0x04;
constexpr std::uint8_t STATE = 0x81;

struct State {
    int protocol;
    bool killed;
    bool esc_init;
    std::optional<double> depth;  // [m] down from the board's zero, if it can read its sensor
    std::uint32_t uptime_ms;
    std::uint32_t stops;
    std::uint32_t rx_errors;
    bool operator==(const State&) const = default;
};

std::string cobs_encode(std::string_view data);
std::optional<std::string> cobs_decode(std::string_view encoded);

std::string frame(std::uint8_t type, std::string_view payload);
std::string thruster_frame(const std::array<double, NUM_THRUSTERS>& commands);
std::string grabber_frame(bool open);

// Only `protocol` is set if that is another than PROTOCOL.
std::optional<State> parse_state(std::string_view record);
// NaN and inf stop the thruster.
double sanitize(double command);

}

}
