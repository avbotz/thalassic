#include "sub_serial_drivers/naviguider_imu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <optional>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <rclcpp_components/register_node_macro.hpp>

namespace sub_serial_drivers {

namespace naviguider {

std::optional<Sample> parse_line(std::string_view line) {
    std::vector<std::string_view> fields;
    for (const auto field : std::views::split(line, ',')) {
        fields.emplace_back(field.begin(), field.end());
    }
    const auto sensor = fields.size() > 1 ? parse_number<int>(fields[1]) : std::nullopt;
    // Values after the timestamp and the sensor ID (manual, "Payload size").
    const size_t size = sensor == GYROSCOPE ? 4 : sensor == GAME_ROTATION_VECTOR ? 5 : 0;
    if (size == 0 || fields.size() != 2 + size) {
        return std::nullopt;
    }
    const auto ticks = parse_number<double>(fields[0]);
    if (!ticks) {
        return std::nullopt;
    }
    Sample sample{*sensor, *ticks, {}, 0.0};
    for (size_t i = 0; i < size; ++i) {
        const auto value = parse_number<double>(fields[2 + i]);
        if (!value) {
            return std::nullopt;
        }
        sample.values[i] = *value;
    }
    sample.accuracy = sample.values[size - 1];
    return sample;
}

bool restarted(double before, double after, double out_of_touch) {
    // Out of touch for longer than the module had been up, the clock is ahead again, but not by as much as it should.
    return (after - before) / TICKS_PER_SECOND < std::max(0.0, 0.9 * out_of_touch - 1.0);
}

}  // namespace naviguider

NaviGuiderImu::NaviGuiderImu(const rclcpp::NodeOptions& options) : SerialNode("naviguider_imu", options) {
    msg_.header.frame_id = declare_parameter<std::string>("frame_id", "imu_link");
    msg_.linear_acceleration_covariance = naviguider::NOT_PROVIDED;
    imu_pub_ = create_publisher<sensor_msgs::msg::Imu>("imu/data", rclcpp::QoS(10).reliable());

    diagnostics_->setHardwareID("naviguider");
    diagnostics_->add("imu", this, &NaviGuiderImu::diagnose);
    // One message per gyro sample.
    imu_diagnostic_ = std::make_unique<diagnostic_updater::HeaderlessTopicDiagnostic>("imu/data", *diagnostics_,
                                                                                      min_rate(naviguider::GYRO_RATE));
}

NaviGuiderImu::~NaviGuiderImu() {
    // A zero sample rate disables a sensor (manual, "Sample_Rate").
    write(std::format("s {},0\rs {},0\r", naviguider::GYROSCOPE, naviguider::GAME_ROTATION_VECTOR));
}

void NaviGuiderImu::on_connect() {
    reconnected_ = true;
    // Nothing the sensors said before this counts.
    gyro_time_.reset();
    gyro_accuracy_.reset();
    // Case-sensitive, CR-terminated. Defaults are sent too: the module keeps settings from an earlier session.
    constexpr const char* SETUP =
        "M1\r"      // standard mounting
        "V0\r"      // non-verbose: numeric sensor IDs, shortest lines
        "J4\r"      // ENU orientation frame
        "m0\r"      // no meta events: nothing reads them
        "D1\r"      // sensor data on, in case a terminal session turned it off
        "s 1,0\r";  // no accelerometer, which nobody needs and which would crowd the link
    write(std::format("{}s {},{}\rs {},{}\r", SETUP, naviguider::GYROSCOPE, naviguider::GYRO_RATE,
                      naviguider::GAME_ROTATION_VECTOR, naviguider::ORIENTATION_RATE));
}

bool NaviGuiderImu::handle_record(std::string_view line) {
    const auto sample = naviguider::parse_line(trim(line));
    if (!sample) {
        return false;
    }
    const auto& v = sample->values;
    const SteadyTime now = std::chrono::steady_clock::now();
    if (sample->sensor == naviguider::GAME_ROTATION_VECTOR) {
        // Not a rotation: all zero (sent while starting; NaN once normalized downstream), or digits lost on the link.
        const double norm = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
        if (std::abs(norm - 1.0) <= naviguider::MAX_QUATERNION_NORM_ERROR) {
            take_orientation(*sample, now);
        }
        return false;
    }
    if (std::ranges::any_of(v.begin(), v.begin() + 3, [](double w) { return std::abs(w) > naviguider::MAX_RATE; })) {
        return false;
    }
    // Already rad/s, as sensor_msgs/Imu wants.
    msg_.angular_velocity.x = v[0];
    msg_.angular_velocity.y = v[1];
    msg_.angular_velocity.z = v[2];
    msg_.angular_velocity_covariance = sample->accuracy >= naviguider::ACCURACY_MEDIUM
                                           ? naviguider::GYRO_COVARIANCE
                                           : naviguider::GYRO_COVARIANCE_UNCALIBRATED;
    gyro_time_ = now;
    gyro_accuracy_ = sample->accuracy;
    return publish(now);
}

void NaviGuiderImu::take_orientation(const naviguider::Sample& sample, SteadyTime now) {
    const auto& [x, y, z, w, _] = sample.values;
    // A line that was only slow to arrive is not one from out of touch.
    const std::chrono::duration<double> out_of_touch = reconnected_ ? now - orientation_time_ : SteadyTime::duration{};
    if (orientation_ticks_ && naviguider::restarted(*orientation_ticks_, sample.ticks, out_of_touch.count())) {
        ++module_restarts_;
        // The turn about the vertical from the module's new orientation to the last one: roll and pitch come from
        // gravity, so they carry on by themselves.
        const auto& last = msg_.orientation;
        const double half = std::atan2(last.z * w - last.w * z - last.x * y + last.y * x,
                                       last.w * w + last.x * x + last.y * y + last.z * z);
        yaw_offset_ = std::remainder(2.0 * half, 2.0 * std::numbers::pi);
        RCLCPP_ERROR(get_logger(),
                     "the module restarted: turning its heading by %.1f deg to carry on from the last one",
                     yaw_offset_ * 180.0 / std::numbers::pi);
    }
    orientation_ticks_ = sample.ticks;
    orientation_time_ = now;
    reconnected_ = false;
    orientation_fresh_ = true;
    const double c = std::cos(yaw_offset_ / 2.0);
    const double s = std::sin(yaw_offset_ / 2.0);
    msg_.orientation.x = c * x - s * y;
    msg_.orientation.y = c * y + s * x;
    msg_.orientation.z = c * z + s * w;
    msg_.orientation.w = c * w - s * z;
}

bool NaviGuiderImu::publish(SteadyTime now) {
    if (reconnected_ || now - orientation_time_ > std::chrono::duration<double>(naviguider::MAX_ORIENTATION_AGE)) {
        ++stale_skipped_;
        return false;
    }
    msg_.orientation_covariance =
        std::exchange(orientation_fresh_, false) ? naviguider::ORIENTATION_COVARIANCE : naviguider::NOT_PROVIDED;
    msg_.header.stamp = this->now();
    imu_pub_->publish(msg_);
    imu_diagnostic_->tick();
    return true;
}

void NaviGuiderImu::diagnose(diagnostic_updater::DiagnosticStatusWrapper& status) {
    status.add("held back for a stale orientation", stale_skipped_);
    status.add("module restarts seen", module_restarts_);
    status.add("last gyro", since(gyro_time_));
    // Whether imu/data keeps coming is its topic status's to report.
    if (!gyro_accuracy_) {
        status.summary(diagnostic_msgs::msg::DiagnosticStatus::OK, "no gyro samples yet");
    } else if (*gyro_accuracy_ < naviguider::ACCURACY_MEDIUM) {
        status.summary(diagnostic_msgs::msg::DiagnosticStatus::WARN,
                       std::format("gyro calibration low (accuracy {:g} of 3)", *gyro_accuracy_));
    } else if (module_restarts_ > 0) {
        status.summary(diagnostic_msgs::msg::DiagnosticStatus::WARN,
                       "the module has restarted: the heading is off by whatever turn was made meanwhile");
    } else {
        status.summary(diagnostic_msgs::msg::DiagnosticStatus::OK,
                       std::format("gyro calibrated (accuracy {:g} of 3)", *gyro_accuracy_));
    }
}

}  // namespace sub_serial_drivers

RCLCPP_COMPONENTS_REGISTER_NODE(sub_serial_drivers::NaviGuiderImu)
