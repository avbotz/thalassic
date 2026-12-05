#pragma once

#include <charconv>
#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <vector>

#include <diagnostic_updater/diagnostic_updater.hpp>
#include <diagnostic_updater/update_functions.hpp>
#include <rclcpp/rclcpp.hpp>

#include "sub_serial_drivers/serial_node_parameters.hpp"
#include "sub_serial_drivers/serial_port.hpp"

namespace sub_serial_drivers {

using SteadyTime = std::chrono::steady_clock::time_point;

// Everything received this long after opening is dropped: a CDC-ACM board delivers what it buffered while the port
// was closed (seconds of maritime state frames) right after the open; an FTDI adapter keeps a few hundred bytes.
constexpr std::chrono::milliseconds SETTLE_TIME{100};

// A node for one serial device sending delimited records: text lines ('\n') or binary frames ('\0'). When the device
// goes away (unplugged, reset), stops taking writes, or sends nothing handle_record() accepts for `data_timeout`, the
// port is closed and retried every `reconnect_period`; on_connect() runs once it is back. Everything runs on the
// executor's thread without blocking for long, so there are no threads or locks.
class SerialNode : public rclcpp::Node {
   protected:
    SerialNode(const std::string& name, const rclcpp::NodeOptions& options, char delimiter = '\n');

    // One record, without its delimiter. True if it shows the device working.
    virtual bool handle_record(std::string_view record) = 0;
    // Runs after each open, to set the device up.
    virtual void on_connect() {}

    // False if not connected, or if the device would not take it, in which case the port is reopened.
    bool write(std::string_view data);
    bool connected() const { return port_ != nullptr; }

    // Its "serial link" status is already added.
    std::unique_ptr<diagnostic_updater::Updater> diagnostics_;
    // Rate check limits for /diagnostics: at least `rate` [Hz] over the last few updates, no upper limit.
    diagnostic_updater::FrequencyStatusParam min_rate(double rate);

   private:
    void poll();
    void connect();
    void disconnect(const std::string& reason);
    void diagnose(diagnostic_updater::DiagnosticStatusWrapper& status);

    const serial_node::Params serial_params_;
    const std::chrono::duration<double> reconnect_period_;
    const std::chrono::duration<double> data_timeout_;
    const char delimiter_;

    std::unique_ptr<SerialPort> port_;
    std::string received_;
    // Dropping up to the next delimiter: the rest of a record cut off by SETTLE_TIME, or of one too long to be real.
    bool skip_record_{true};
    std::optional<SteadyTime> last_open_attempt_;
    SteadyTime connected_at_;
    std::optional<SteadyTime> last_data_;
    int disconnects_{0};
    rclcpp::TimerBase::SharedPtr poll_timer_;
    // What min_rate() hands out: the rate checks keep pointers to their limits.
    std::deque<double> min_rates_;
    double no_max_rate_{std::numeric_limits<double>::infinity()};
};

// "never", or how long ago `time` was, for /diagnostics.
std::string since(std::optional<SteadyTime> time);

// `text` without the spaces and line endings around it.
std::string_view trim(std::string_view text);

// `text` cut at each `delimiter`, empty fields included.
std::vector<std::string_view> split(std::string_view text, char delimiter);

// `text` (surrounding spaces allowed) as a number, if it is exactly one and finite.
template <class T>
std::optional<T> parse_number(std::string_view text) {
    text = trim(text);
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (text.empty() || error != std::errc() || end != text.data() + text.size()) {
        return std::nullopt;
    }
    if constexpr (std::is_floating_point_v<T>) {
        // from_chars reads "nan" and "inf", neither of which is a measurement.
        if (!std::isfinite(value)) {
            return std::nullopt;
        }
    }
    return value;
}

}  // namespace sub_serial_drivers
