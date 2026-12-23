#include "sub_serial_drivers/naviguider_imu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <rclcpp_components/register_node_macro.hpp>

namespace sub_serial_drivers {

namespace naviguider {

std::optional<Sample> parse_line(std::string_view line) {
    const std::vector<std::string_view> fields = split(line, ',');
    const auto sensor = fields.size() > 1 ? parse_number<int>(fields[1]) : std::nullopt;
    // Values after the timestamp and the sensor ID (manual, "Payload size").
    const size_t size = sensor == ACCELEROMETER || sensor == GYROSCOPE ? 4 : sensor == GAME_ROTATION_VECTOR ? 5 : 0;
    const auto ticks = parse_number<double>(fields[0]);
    if (size == 0 || fields.size() != 2 + size || !ticks) {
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
    const double advanced = (after - before) / TICKS_PER_SECOND;
    if (advanced < 0.0) {
        // Unless it wrapped, which leaves it about where it should be.
        return std::abs(advanced + WRAP_PERIOD - out_of_touch) > 10.0;
    }
    // Out of touch for longer than the module had been up, the clock is ahead again, but not by as much as it should.
    return advanced < 0.9 * out_of_touch - 1.0;
}

}  // namespace naviguider

NaviGuiderImu::NaviGuiderImu(const rclcpp::NodeOptions& options)
    : SerialNode("naviguider_imu", options),
      // Read-only, so the listener is not needed after this.
      params_(naviguider_imu::ParamListener(get_node_parameters_interface(), get_logger()).get_params()),
      sensors_{{{naviguider::ACCELEROMETER, "accelerometer", params_.accel_rate, {}, {}},
                {naviguider::GYROSCOPE, "gyro", params_.gyro_rate, {}, {}},
                {naviguider::GAME_ROTATION_VECTOR, "orientation", params_.orientation_rate, {}, {}}}} {
    std::int64_t bytes_per_second = 0;
    for (const Sensor& s : sensors_) {
        bytes_per_second += s.rate * naviguider::line_bytes(s.id);
    }
    // At 8N1 a byte is 10 bits on the wire.
    const auto baud = get_parameter("baud").as_int();
    if (bytes_per_second * 10 > naviguider::LINK_BUDGET * static_cast<double>(baud)) {
        RCLCPP_WARN(get_logger(),
                    "these rates need up to %ld bytes/s, more than %g%% of %ld baud: the module would drop samples",
                    bytes_per_second, naviguider::LINK_BUDGET * 100.0, baud);
    }

    msg_.header.frame_id = params_.frame_id;
    msg_.angular_velocity_covariance = naviguider::GYRO_COVARIANCE;
    imu_pub_ = create_publisher<sensor_msgs::msg::Imu>("imu/data", rclcpp::QoS(10).reliable());

    diagnostics_->setHardwareID("naviguider");
    diagnostics_->add("imu", this, &NaviGuiderImu::diagnose);
    // One message per gyro sample.
    imu_diagnostic_ = std::make_unique<diagnostic_updater::HeaderlessTopicDiagnostic>(
        "imu/data", *diagnostics_, min_rate(static_cast<double>(sensor(naviguider::GYROSCOPE).rate)));
}

NaviGuiderImu::~NaviGuiderImu() {
    // A zero sample rate disables a sensor (manual, "Sample_Rate").
    std::string commands;
    for (const Sensor& s : sensors_) {
        commands += std::format("s {},0\r", s.id);
    }
    write(commands);
}

void NaviGuiderImu::on_connect() {
    reconnected_ = true;
    // Nothing the sensors said before this counts.
    for (Sensor& s : sensors_) {
        s.last_heard.reset();
        s.accuracy.reset();
        s.fresh = false;
    }
    // Case-sensitive, CR-terminated. Defaults are sent too: the module keeps settings from an earlier session.
    std::string commands =
        "M1\r"   // standard mounting
        "V0\r"   // non-verbose: numeric sensor IDs, shortest lines
        "J4\r"   // ENU orientation frame
        "m0\r"   // no meta events: nothing reads them
        "D1\r";  // sensor data on, in case a terminal session turned it off
    // Disabled ones too, so none left running by an earlier session crowds the link.
    for (const Sensor& s : sensors_) {
        commands += std::format("s {},{}\r", s.id, s.rate);
    }
    write(commands);
}

bool NaviGuiderImu::handle_record(std::string_view line) {
    const auto sample = naviguider::parse_line(trim(line));
    if (!sample || sensor(sample->sensor).rate <= 0) {
        return false;
    }
    const auto& v = sample->values;
    const SteadyTime now = std::chrono::steady_clock::now();
    if (sample->sensor == naviguider::GAME_ROTATION_VECTOR) {
        // Not a rotation: all zero (sent while starting; NaN once normalized downstream), or digits lost on the link.
        const double norm = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
        if (std::abs(norm - 1.0) > naviguider::MAX_QUATERNION_NORM_ERROR || !take_orientation(*sample, now)) {
            return false;
        }
    } else if (sample->sensor == naviguider::ACCELEROMETER) {
        msg_.linear_acceleration.x = v[0];
        msg_.linear_acceleration.y = v[1];
        msg_.linear_acceleration.z = v[2];
    } else {
        if (std::ranges::any_of(v.begin(), v.begin() + 3,
                                [](double w) { return std::abs(w) > naviguider::MAX_RATE; })) {
            return false;
        }
        // Already rad/s, as sensor_msgs/Imu wants.
        msg_.angular_velocity.x = v[0];
        msg_.angular_velocity.y = v[1];
        msg_.angular_velocity.z = v[2];
        msg_.angular_velocity_covariance = sample->accuracy >= naviguider::ACCURACY_MEDIUM
                                               ? naviguider::GYRO_COVARIANCE
                                               : naviguider::GYRO_COVARIANCE_UNCALIBRATED;
    }
    Sensor& s = sensor(sample->sensor);
    s.last_heard = now;
    s.accuracy = sample->accuracy;
    s.fresh = true;
    return sample->sensor == naviguider::GYROSCOPE && publish(now);
}

bool NaviGuiderImu::take_orientation(const naviguider::Sample& sample, SteadyTime now) {
    const auto& [x, y, z, w, _] = sample.values;
    // A line that was only slow to arrive is not one from out of touch.
    const std::chrono::duration<double> out_of_touch = reconnected_ ? now - orientation_time_ : SteadyTime::duration{};
    const std::optional<double> first = std::exchange(other_ticks_, std::nullopt);
    if (orientation_ticks_ && naviguider::restarted(*orientation_ticks_, sample.ticks, out_of_touch.count())) {
        if (!first || naviguider::restarted(*first, sample.ticks, 0.0)) {
            other_ticks_ = sample.ticks;
            return false;
        }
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
    const double c = std::cos(yaw_offset_ / 2.0);
    const double s = std::sin(yaw_offset_ / 2.0);
    msg_.orientation.x = c * x - s * y;
    msg_.orientation.y = c * y + s * x;
    msg_.orientation.z = c * z + s * w;
    msg_.orientation.w = c * w - s * z;
    return true;
}

bool NaviGuiderImu::publish(SteadyTime now) {
    // Until the accelerometer and orientation report after a start, their fields are unmeasured defaults; once one
    // stops, they are stale. Either way, nothing goes out.
    const std::chrono::duration<double> max_age(params_.max_sample_age);
    for (const Sensor& s : sensors_) {
        if (s.id != naviguider::GYROSCOPE && s.rate > 0 && (!s.last_heard || now - *s.last_heard > max_age)) {
            ++stale_skipped_;
            return false;
        }
    }
    // A disabled sensor is never fresh, so its field is never provided.
    msg_.orientation_covariance =
        sensor(naviguider::GAME_ROTATION_VECTOR).fresh ? naviguider::ORIENTATION_COVARIANCE : naviguider::NOT_PROVIDED;
    msg_.linear_acceleration_covariance =
        sensor(naviguider::ACCELEROMETER).fresh ? naviguider::ACCEL_COVARIANCE : naviguider::NOT_PROVIDED;
    msg_.header.stamp = this->now();
    imu_pub_->publish(msg_);
    imu_diagnostic_->tick();
    for (Sensor& s : sensors_) {
        s.fresh = false;
    }
    return true;
}

NaviGuiderImu::Sensor& NaviGuiderImu::sensor(int id) { return *std::ranges::find(sensors_, id, &Sensor::id); }

void NaviGuiderImu::diagnose(diagnostic_updater::DiagnosticStatusWrapper& status) {
    status.add("held back for a stale accelerometer or orientation", stale_skipped_);
    status.add("module restarts seen", module_restarts_);
    for (const Sensor& s : sensors_) {
        if (s.rate > 0) {
            status.add(std::format("last {}", s.name), since(s.last_heard));
            status.add(std::format("{} accuracy", s.name), s.accuracy ? std::format("{:g}", *s.accuracy) : "none yet");
        }
    }
    // Whether imu/data keeps coming is its topic status's to report.
    const std::optional<double> gyro_accuracy = sensor(naviguider::GYROSCOPE).accuracy;
    if (!gyro_accuracy) {
        status.summary(diagnostic_msgs::msg::DiagnosticStatus::OK, "no gyro samples yet");
    } else if (*gyro_accuracy < naviguider::ACCURACY_MEDIUM) {
        status.summary(diagnostic_msgs::msg::DiagnosticStatus::WARN,
                       std::format("gyro calibration low (accuracy {:g} of 3)", *gyro_accuracy));
    } else if (module_restarts_ > 0) {
        status.summary(diagnostic_msgs::msg::DiagnosticStatus::WARN,
                       "the module has restarted: the heading is off by whatever turn was made meanwhile");
    } else {
        status.summary(diagnostic_msgs::msg::DiagnosticStatus::OK,
                       std::format("gyro calibrated (accuracy {:g} of 3)", *gyro_accuracy));
    }
}

}  // namespace sub_serial_drivers

RCLCPP_COMPONENTS_REGISTER_NODE(sub_serial_drivers::NaviGuiderImu)
