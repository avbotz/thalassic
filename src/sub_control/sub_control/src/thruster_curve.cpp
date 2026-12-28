#include "sub_control/thruster_curve.hpp"

#include "sub_control/thrust_table.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace sub_control {

namespace {

using MeasuredCurves = std::array<std::array<double, THRUST_COMMAND_COUNT>, THRUST_VOLTAGE_COUNT>;

constexpr double HIGHEST_VOLTAGE = 20.0;  // [V]
constexpr double NO_FORCE = 1e-6;         // [N]

template <size_t N>
size_t upper_point(const std::array<double, N>& grid, double x) {
    return static_cast<size_t>(std::lower_bound(grid.begin() + 1, grid.end() - 1, x) - grid.begin());
}

std::vector<double> curve_at(const MeasuredCurves& measured, double voltage) {
    const size_t upper = upper_point(THRUST_VOLTAGES, voltage);
    const double fraction =
        (voltage - THRUST_VOLTAGES[upper - 1]) / (THRUST_VOLTAGES[upper] - THRUST_VOLTAGES[upper - 1]);
    std::vector<double> curve;
    for (size_t i = 0; i < THRUST_COMMANDS.size(); ++i) {
        curve.push_back(std::lerp(measured[upper - 1][i], measured[upper][i], fraction));
    }
    return curve;
}

double interpolate(const std::vector<double>& curve, double command) {
    command = std::clamp(command, THRUST_COMMANDS.front(), THRUST_COMMANDS.back());
    const size_t i = upper_point(THRUST_COMMANDS, command);
    const double fraction = (command - THRUST_COMMANDS[i - 1]) / (THRUST_COMMANDS[i] - THRUST_COMMANDS[i - 1]);
    return std::lerp(curve[i - 1], curve[i], fraction);
}

}

ThrusterCurve::ThrusterCurve(double voltage) : forces_(curve_at(THRUST_FORCES, voltage)) {}

double ThrusterCurve::force(double command, bool reversed) const {
    return interpolate(forces_, reversed ? -command : command);
}

double ThrusterCurve::command(double force, bool reversed) const {
    return reversed ? -right_hand_command(force) : right_hand_command(force);
}

double ThrusterCurve::current(double command, bool reversed) {
    static const std::vector<double> currents = curve_at(THRUST_CURRENTS, HIGHEST_VOLTAGE);
    return interpolate(currents, reversed ? -command : command);
}

double ThrusterCurve::right_hand_command(double force) const {
    // NaN would fail every comparison below and end at full thrust.
    if (std::isnan(force) || std::fabs(force) < NO_FORCE) {
        return 0.0;
    }
    if (force <= forces_.front()) {
        return -1.0;
    }
    if (force >= forces_.back()) {
        return 1.0;
    }
    // Outwards from the middle: the curve is flat across the deadband, and not quite monotonic.
    const int side = force > 0.0 ? 1 : -1;
    int i = static_cast<int>(forces_.size() - 1) / 2 + side;
    while (side * (forces_[i] - force) < 0.0) {
        i += side;
    }
    const double fraction = (force - forces_[i - side]) / (forces_[i] - forces_[i - side]);
    return std::lerp(THRUST_COMMANDS[i - side], THRUST_COMMANDS[i], fraction);
}

}
