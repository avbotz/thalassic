#include "sub_control/utils.hpp"

#include "sub_control/thrust_table.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace {

using Curve = std::array<double, THRUST_COMMAND_COUNT>;
using CurvePerVoltage = std::array<Curve, THRUST_VOLTAGE_COUNT>;

// `measured` interpolated between the measured voltages.
Curve curve_at(const CurvePerVoltage& measured, double voltage) {
    voltage = std::clamp(voltage, THRUST_VOLTAGES.front(), THRUST_VOLTAGES.back());
    size_t upper = 1;
    while (upper < THRUST_VOLTAGES.size() - 1 && THRUST_VOLTAGES[upper] < voltage) {
        ++upper;
    }
    const double fraction =
        (voltage - THRUST_VOLTAGES[upper - 1]) / (THRUST_VOLTAGES[upper] - THRUST_VOLTAGES[upper - 1]);
    Curve curve{};
    for (size_t i = 0; i < curve.size(); ++i) {
        curve[i] = measured[upper - 1][i] + fraction * (measured[upper][i] - measured[upper - 1][i]);
    }
    return curve;
}

// `curve` at a command in [-1, 1].
double interpolate(const Curve& curve, double command) {
    command = std::clamp(command, THRUST_COMMANDS.front(), THRUST_COMMANDS.back());
    size_t i = 1;
    while (i < curve.size() - 1 && THRUST_COMMANDS[i] < command) {
        ++i;
    }
    const double fraction = (command - THRUST_COMMANDS[i - 1]) / (THRUST_COMMANDS[i] - THRUST_COMMANDS[i - 1]);
    return curve[i - 1] + fraction * (curve[i] - curve[i - 1]);
}

double active_voltage = DEFAULT_THRUSTER_VOLTAGE;
Curve active_curve = curve_at(THRUST_FORCES, DEFAULT_THRUSTER_VOLTAGE);
Curve current_curve = curve_at(THRUST_CURRENTS, DEFAULT_CURRENT_VOLTAGE);

}  // namespace

void set_thruster_voltage(double voltage) {
    if (std::isnan(voltage)) {
        return;
    }
    active_voltage = std::clamp(voltage, THRUST_VOLTAGES.front(), THRUST_VOLTAGES.back());
    active_curve = curve_at(THRUST_FORCES, active_voltage);
}

double thruster_voltage() { return active_voltage; }

double force_to_norm(double force_n) {
    // NaN fails every comparison below and would fall through to full scale.
    if (std::isnan(force_n) || std::fabs(force_n) < 1e-6) {
        return 0.0;
    }
    if (force_n <= active_curve.front()) {
        return -1.0;
    }
    if (force_n >= active_curve.back()) {
        return 1.0;
    }

    // First command giving the force on its side of zero: the curve is flat across the deadband, and noise makes
    // a few neighbouring points non-monotonic.
    const size_t zero = (active_curve.size() - 1) / 2;
    if (force_n > 0.0) {
        for (size_t i = zero + 1; i < active_curve.size(); ++i) {
            if (active_curve[i] >= force_n) {
                const double o0 = active_curve[i - 1];
                const double o1 = active_curve[i];
                const double t = (o1 > o0) ? (force_n - o0) / (o1 - o0) : 0.0;
                return THRUST_COMMANDS[i - 1] + t * (THRUST_COMMANDS[i] - THRUST_COMMANDS[i - 1]);
            }
        }
        return 1.0;
    }
    for (size_t i = zero; i-- > 0;) {
        if (active_curve[i] <= force_n) {
            const double o0 = active_curve[i + 1];
            const double o1 = active_curve[i];
            const double t = (o1 < o0) ? (force_n - o0) / (o1 - o0) : 0.0;
            return THRUST_COMMANDS[i + 1] + t * (THRUST_COMMANDS[i] - THRUST_COMMANDS[i + 1]);
        }
    }
    return -1.0;
}

double norm_to_force(double normalized) { return std::isnan(normalized) ? 0.0 : interpolate(active_curve, normalized); }

double thruster_command(double force_n, bool reversed) {
    return reversed ? -force_to_norm(force_n) : force_to_norm(force_n);
}

double thruster_force(double command, bool reversed) {
    return reversed ? norm_to_force(-command) : norm_to_force(command);
}

void set_current_voltage(double voltage) {
    if (!std::isnan(voltage)) {
        current_curve = curve_at(THRUST_CURRENTS, voltage);
    }
}

double thruster_current(double command, bool reversed) {
    return std::isnan(command) ? 0.0 : interpolate(current_curve, reversed ? -command : command);
}

double wrap_angle(double angle) { return std::remainder(angle, 2.0 * std::numbers::pi); }

Eigen::Quaterniond quaternion_from_rpy(const Eigen::Vector3d& rpy) {
    return Eigen::Quaterniond(Eigen::AngleAxisd(rpy.z(), Eigen::Vector3d::UnitZ()) *
                              Eigen::AngleAxisd(rpy.y(), Eigen::Vector3d::UnitY()) *
                              Eigen::AngleAxisd(rpy.x(), Eigen::Vector3d::UnitX()));
}

Eigen::Vector3d rpy_from_quaternion(const Eigen::Quaterniond& q) {
    const Eigen::Quaterniond n = q.normalized();
    const double w = n.w();
    const double x = n.x();
    const double y = n.y();
    const double z = n.z();
    const double roll = std::atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y));
    const double pitch = std::asin(std::clamp(2.0 * (w * y - z * x), -1.0, 1.0));
    const double yaw = std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
    return {roll, pitch, yaw};
}

Eigen::Vector3d attitude_error(const Eigen::Quaterniond& target, const Eigen::Quaterniond& current) {
    // AngleAxis takes the short way round.
    const Eigen::AngleAxisd error(current.normalized().conjugate() * target.normalized());
    return error.angle() * error.axis();
}

Eigen::Vector3d euler_rates_to_body(const Eigen::Vector3d& rpy, const Eigen::Vector3d& rates) {
    const double sr = std::sin(rpy.x());
    const double cr = std::cos(rpy.x());
    const double sp = std::sin(rpy.y());
    const double cp = std::cos(rpy.y());
    return {rates.x() - sp * rates.z(), cr * rates.y() + sr * cp * rates.z(), -sr * rates.y() + cr * cp * rates.z()};
}
