#pragma once

// Validators rsl lacks: its gt<> lets inf through, and its bounds let NaN through (every comparison with it is false).

#include <algorithm>
#include <cmath>
#include <format>
#include <string>

#include <rclcpp/parameter.hpp>
#include <tl/expected.hpp>

namespace sub_serial_drivers {

inline tl::expected<void, std::string> finite(const rclcpp::Parameter& parameter) {
    if (std::isfinite(parameter.as_double())) {
        return {};
    }
    return tl::unexpected(
        std::format("Parameter '{}' must be finite, not '{}'", parameter.get_name(), parameter.as_double()));
}

inline tl::expected<void, std::string> all_finite(const rclcpp::Parameter& parameter) {
    if (std::ranges::all_of(parameter.as_double_array(), [](double value) { return std::isfinite(value); })) {
        return {};
    }
    return tl::unexpected(std::format("Parameter '{}' must be finite numbers", parameter.get_name()));
}

}  // namespace sub_serial_drivers
