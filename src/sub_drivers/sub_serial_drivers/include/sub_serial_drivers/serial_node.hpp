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

#include <diagnostic_updater/diagnostic_updater.hpp>
#include <diagnostic_updater/update_functions.hpp>
#include <rclcpp/rclcpp.hpp>

#include "sub_serial_drivers/serial_node_parameters.hpp"
#include "sub_serial_drivers/serial_port.hpp"

namespace sub_serial_drivers {

using SteadyTime = std::chrono::steady_clock::time_point;

// A CDC-ACM board first delivers seconds of old states.
constexpr std::chrono::milliseconds SETTLE_TIME{100};

// Opens the port again when the device goes away, takes no writes, or sends nothing that handle_record() accepts.
class SerialNode : public rclcpp::Node {
   protected:
    SerialNode(const std::string& name, const rclcpp::NodeOptions& options, char delimiter = '\n');

    // True if it shows that the device works.
    virtual bool handle_record(std::string_view record) = 0;
    virtual void on_connect() {}

    bool write(std::string_view data);
    bool connected() const { return port_ != nullptr; }

    std::unique_ptr<diagnostic_updater::Updater> diagnostics_;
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
    bool skip_record_{true};
    std::optional<SteadyTime> last_open_attempt_;
    SteadyTime connected_at_;
    std::optional<SteadyTime> last_data_;
    int disconnects_{0};
    rclcpp::TimerBase::SharedPtr poll_timer_;
    // The diagnostics keep pointers to their limits.
    std::deque<double> min_rates_;
    double no_max_rate_{std::numeric_limits<double>::infinity()};
};

std::string since(std::optional<SteadyTime> time);

std::string_view trim(std::string_view text);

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

}
