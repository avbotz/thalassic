#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <numbers>
#include <optional>
#include <string_view>

#include <diagnostic_updater/diagnostic_updater.hpp>
#include <diagnostic_updater/publisher.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>

#include "sub_serial_drivers/naviguider_imu_parameters.hpp"
#include "sub_serial_drivers/serial_node.hpp"

namespace sub_serial_drivers {

// NaviGuider UART protocol (UART user manual V1.7). In non-verbose mode (V0) each line is
// "<timestamp>, <sensor ID>, <values>..." ending LF CR. Fixed at 115200 baud.
namespace naviguider {

// Virtual sensor IDs (manual, Table 4-2).
constexpr int ACCELEROMETER = 1;          // X, Y, Z [m/s^2], accuracy
constexpr int GYROSCOPE = 4;              // X, Y, Z [rad/s], accuracy
constexpr int GAME_ROTATION_VECTOR = 15;  // 6-DOF accel+gyro quaternion: QX, QY, QZ, QW, accuracy

// Longest line each sends [bytes]: 10-digit timestamp, ID, each value as %f (up to "-19.613300"), LF CR.
constexpr int line_bytes(int sensor) {
    switch (sensor) {
        case ACCELEROMETER:
            return 61;
        case GYROSCOPE:
            return 58;
        default:
            return 70;
    }
}
// Share of the link the sensors may use, leaving room for the module's own timing and command replies.
constexpr double LINK_BUDGET = 0.9;
constexpr double BAUD = 115200.0;

// Accel and gyro accuracy is the SENtral-A2 calibration status on Android's SENSOR_STATUS_* scale: 0 unreliable,
// 1 low, 2 medium, 3 high. A still gyro reports 2 or 3. The game rotation vector's is undefined: diagnostics only.
constexpr double ACCURACY_MEDIUM = 2.0;
// A unit quaternion printed to six decimals has a norm within ~1e-5 of 1; one with digits lost usually does not.
constexpr double MAX_QUATERNION_NORM_ERROR = 0.01;
// The gyro's full scale, 2000 deg/s [rad/s]: a larger rate is a number garbled on the link.
constexpr double MAX_RATE = 35.0;
// The module's clock, which starts with it: 32 bits, wrapping every 37 hours.
constexpr double TICKS_PER_SECOND = 32000.0;
constexpr double WRAP_PERIOD = 4294967296.0 / TICKS_PER_SECOND;  // [s]

// Roll, pitch, yaw [rad^2], measured still on the bench.
constexpr std::array<double, 9> ORIENTATION_COVARIANCE = {2.071706e-07,  -9.010312e-08, -1.519626e-08,  //
                                                          -9.010312e-08, 1.985541e-07,  4.694574e-09,   //
                                                          -1.519626e-08, 4.694574e-09,  3.373885e-09};
// [(rad/s)^2], measured still on the bench, mostly at accuracy 3.
constexpr std::array<double, 9> GYRO_COVARIANCE = {2.234328e-06,  3.029158e-07, -2.190460e-08,  //
                                                   3.029158e-07,  1.560898e-05, 2.350362e-06,   //
                                                   -2.190460e-08, 2.350362e-06, 2.446427e-06};
// Typical zero-rate offset of an uncalibrated MEMS gyro [rad/s].
constexpr double UNCALIBRATED_GYRO_BIAS = 3.0 * std::numbers::pi / 180.0;
// Gyro covariance below ACCURACY_MEDIUM: the offset's variance added to the diagonal.
constexpr std::array<double, 9> GYRO_COVARIANCE_UNCALIBRATED = [] {
    std::array<double, 9> covariance = GYRO_COVARIANCE;
    for (const int i : {0, 4, 8}) {
        covariance[i] += UNCALIBRATED_GYRO_BIAS * UNCALIBRATED_GYRO_BIAS;
    }
    return covariance;
}();
constexpr std::array<double, 9> ACCEL_COVARIANCE = {1e-2, 0.0, 0.0, 0.0, 1e-2, 0.0, 0.0, 0.0, 1e-2};
// Covariance of an unmeasured field (sensor_msgs/Imu).
constexpr std::array<double, 9> NOT_PROVIDED = {-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

struct Sample {
    int sensor;
    double ticks;  // when, by the module's clock
    // As many as the sensor sends, the last being its accuracy.
    std::array<double, 5> values;
    double accuracy;
};

// A line from one of those three sensors; nothing for verbose text, a meta event, another sensor, a missing value or
// two lines in one (bytes lost on the link), or a non-finite value.
std::optional<Sample> parse_line(std::string_view line);
// Whether the module restarted between two samples, given their ticks and the time out of touch in between [s].
bool restarted(double before, double after, double out_of_touch);

}  // namespace naviguider

// NaviGuider IMU over USB serial, as sensor_msgs/Imu on imu/data (ENU).
//
// Each gyro sample is published with the latest orientation and acceleration, only while both are fresh
// (`max_sample_age`): a sensor that stops makes imu/data stop (sub_control treats that as losing attitude) rather than
// repeat its last value. An orientation or acceleration unchanged since the previous message is marked not provided
// (covariance -1), so the EKF fuses each sample once. Nothing published for `data_timeout` (module rebooted, or missed
// its start commands while booting) reopens the port and restarts the sensors. Below medium accuracy the rate
// covariance includes a typical uncalibrated gyro offset and the diagnostics warn.
//
// The module has no compass: its heading starts from an arbitrary zero each time it does. When it restarts, its heading
// carries on from the last one, so that only the turn made meanwhile is lost.
class NaviGuiderImu : public SerialNode {
   public:
    explicit NaviGuiderImu(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
    ~NaviGuiderImu() override;

   private:
    struct Sensor {
        int id;
        const char* name;
        std::int64_t rate;  // [Hz]; 0 disables it
        // Since the sensors were last started.
        std::optional<SteadyTime> last_heard;
        std::optional<double> accuracy;
        // A sample has arrived since the last message.
        bool fresh{false};
    };

    bool handle_record(std::string_view line) override;
    void on_connect() override;
    // Publishes unless the acceleration or orientation is stale; whether it did.
    bool publish(SteadyTime now);
    Sensor& sensor(int id);
    // Takes an orientation, in the heading the module had before it last restarted. False for one that has to wait for
    // the next, to tell whether that was a restart.
    bool take_orientation(const naviguider::Sample& sample, SteadyTime now);
    void diagnose(diagnostic_updater::DiagnosticStatusWrapper& status);

    const naviguider_imu::Params params_;
    std::array<Sensor, 3> sensors_;

    // The last orientation's, whichever session it came from.
    std::optional<double> orientation_ticks_;
    SteadyTime orientation_time_;
    bool reconnected_{false};  // since then
    // The first by another clock: the module's own since it restarted if the next one goes by it too, or else a number
    // that lost digits on the link.
    std::optional<double> other_ticks_;
    // Added to the module's heading [rad].
    double yaw_offset_{0.0};
    int module_restarts_{0};

    sensor_msgs::msg::Imu msg_;
    rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_pub_;
    std::unique_ptr<diagnostic_updater::HeaderlessTopicDiagnostic> imu_diagnostic_;
    int stale_skipped_{0};
};

}  // namespace sub_serial_drivers
