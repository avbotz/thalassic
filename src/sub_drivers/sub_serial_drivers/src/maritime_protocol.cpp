#include "sub_serial_drivers/maritime_protocol.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

namespace sub_serial_drivers {

namespace maritime {

namespace {

constexpr size_t STATE_SIZE = 18;
constexpr std::uint8_t STATE_KILLED = 1 << 0;
constexpr std::uint8_t STATE_DEPTH_VALID = 1 << 1;
constexpr std::uint8_t STATE_ESC_INIT = 1 << 2;

void put_u32(std::string& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        out += static_cast<char>(value >> (8 * i));
    }
}

std::uint32_t get_u32(std::string_view in) {
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
        value |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(in[i])) << (8 * i);
    }
    return value;
}

}

std::string cobs_encode(std::string_view data) {
    // Blocks of up to 254 nonzero bytes, each after its length + 1. A zero follows each but those of 0xFF.
    std::string out(1, '\0');
    size_t code_at = 0;
    const auto finish = [&]() {
        out[code_at] = static_cast<char>(out.size() - code_at);
        code_at = out.size();
        out += '\0';
    };
    for (const char byte : data) {
        if (out.size() - code_at == 0xFF) {
            finish();
        }
        if (byte == '\0') {
            finish();
        } else {
            out += byte;
        }
    }
    out[code_at] = static_cast<char>(out.size() - code_at);
    return out;
}

std::optional<std::string> cobs_decode(std::string_view encoded) {
    std::string out;
    for (size_t i = 0; i < encoded.size();) {
        const size_t code = static_cast<std::uint8_t>(encoded[i]);
        if (code == 0 || i + code > encoded.size()) {
            return std::nullopt;
        }
        const std::string_view block = encoded.substr(i + 1, code - 1);
        if (block.find('\0') != std::string_view::npos) {
            return std::nullopt;
        }
        out += block;
        i += code;
        if (code != 0xFF && i < encoded.size()) {
            out += '\0';
        }
    }
    return out;
}

std::string frame(std::uint8_t type, std::string_view payload) {
    std::string body(1, static_cast<char>(type));
    body += payload;
    // The first delimiter ends a frame that was cut off when the port closed.
    return '\0' + cobs_encode(body) + '\0';
}

std::optional<State> parse_state(std::string_view record) {
    const auto body = cobs_decode(record);
    if (!body || body->size() < 2 || static_cast<std::uint8_t>((*body)[0]) != STATE) {
        return std::nullopt;
    }
    const std::string_view payload = std::string_view(*body).substr(1);
    State state{};
    state.protocol = static_cast<std::uint8_t>(payload[0]);
    if (state.protocol != PROTOCOL) {
        return state;
    }
    if (payload.size() != STATE_SIZE) {
        return std::nullopt;
    }
    const auto flags = static_cast<std::uint8_t>(payload[1]);
    const auto depth = std::bit_cast<float>(get_u32(payload.substr(2)));
    state.killed = (flags & STATE_KILLED) != 0;
    state.esc_init = (flags & STATE_ESC_INIT) != 0;
    if ((flags & STATE_DEPTH_VALID) != 0 && std::isfinite(depth)) {
        state.depth = depth;
    }
    state.uptime_ms = get_u32(payload.substr(6));
    state.stops = get_u32(payload.substr(10));
    state.rx_errors = get_u32(payload.substr(14));
    return state;
}

double sanitize(double command) {
    return std::isfinite(command) ? std::clamp(command, -MAX_COMMAND, MAX_COMMAND) : 0.0;
}

std::string thruster_frame(const std::array<double, NUM_THRUSTERS>& commands) {
    std::string payload;
    for (const double command : commands) {
        put_u32(payload, std::bit_cast<std::uint32_t>(static_cast<float>(command)));
    }
    return frame(THRUSTERS, payload);
}

std::string grabber_frame(bool open) {
    std::string payload;
    put_u32(payload, std::bit_cast<std::uint32_t>(open ? 0.0f : 1.0f));
    return frame(GRABBER, payload);
}

}

}
