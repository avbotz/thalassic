#pragma once

#include <array>
#include <memory>
#include <numbers>
#include <optional>
#include <string_view>

#include <diagnostic_updater/diagnostic_updater.hpp>
#include <diagnostic_updater/publisher.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>

#include "sub_serial_drivers/serial_node.hpp"

namespace sub_serial_drivers {

// UART user manual V1.7. A line is "<timestamp>, <sensor ID>, <values>...", at 115200 baud.
namespace naviguider {

// Virtual sensors (Table 4-2)
constexpr int GYROSCOPE = 4;              // x, y, z [rad/s], accuracy
constexpr int GAME_ROTATION_VECTOR = 15;  // x, y, z, w by accelerometer and gyro, accuracy

constexpr int GYRO_RATE = 100;        // [Hz]
constexpr int ORIENTATION_RATE = 50;  // [Hz]

constexpr double MAX_ORIENTATION_AGE = 0.2;         // [s]
constexpr double ACCURACY_MEDIUM = 2.0;             // of the gyro, from 0 to 3
constexpr double MAX_QUATERNION_NORM_ERROR = 0.01;  // or the line has lost digits
constexpr double MAX_RATE = 35.0;                   // [rad/s]
constexpr double TICKS_PER_SECOND = 32000.0;

// Roll, pitch, yaw [rad^2], measured still on the bench.
constexpr std::array<double, 9> ORIENTATION_COVARIANCE = {2.071706e-07,  -9.010312e-08, -1.519626e-08,  //
                                                          -9.010312e-08, 1.985541e-07,  4.694574e-09,   //
                                                          -1.519626e-08, 4.694574e-09,  3.373885e-09};
// [(rad/s)^2], measured still on the bench.
constexpr std::array<double, 9> GYRO_COVARIANCE = {2.234328e-06,  3.029158e-07, -2.190460e-08,  //
                                                   3.029158e-07,  1.560898e-05, 2.350362e-06,   //
                                                   -2.190460e-08, 2.350362e-06, 2.446427e-06};
constexpr double UNCALIBRATED_GYRO_BIAS = 3.0 * std::numbers::pi / 180.0;  // [rad/s]
constexpr std::array<double, 9> GYRO_COVARIANCE_UNCALIBRATED = [] {
    std::array<double, 9> covariance = GYRO_COVARIANCE;
    for (const int i : {0, 4, 8}) {
        covariance[i] += UNCALIBRATED_GYRO_BIAS * UNCALIBRATED_GYRO_BIAS;
    }
    return covariance;
}();
constexpr std::array<double, 9> NOT_PROVIDED = {-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

struct Sample {
    int sensor;
    double ticks;
    std::array<double, 5> values;
    double accuracy;
};

std::optional<Sample> parse_line(std::string_view line);
bool restarted(double before, double after, double out_of_touch);

}

// PNI's NaviGuider as imu/data (ENU). An orientation goes out only once, so that the EKF takes it once.
// The module has no compass: after a restart its heading is turned to carry on from the last one.
class NaviGuiderImu : public SerialNode {
   public:
    explicit NaviGuiderImu(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
    ~NaviGuiderImu() override;

   private:
    bool handle_record(std::string_view line) override;
    void on_connect() override;
    bool publish(SteadyTime now);
    void take_orientation(const naviguider::Sample& sample, SteadyTime now);
    void diagnose(diagnostic_updater::DiagnosticStatusWrapper& status);

    std::optional<SteadyTime> gyro_time_;
    std::optional<double> gyro_accuracy_;
    std::optional<double> orientation_ticks_;
    SteadyTime orientation_time_;
    bool reconnected_{false};
    bool orientation_unpublished_{false};
    double yaw_offset_{0.0};
    int module_restarts_{0};

    sensor_msgs::msg::Imu msg_;
    rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_pub_;
    std::unique_ptr<diagnostic_updater::HeaderlessTopicDiagnostic> imu_diagnostic_;
    int stale_skipped_{0};
};

}
