// The NaviGuider driver against a pretend module on a pseudo-terminal.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>

#include "fake_device.hpp"
#include "sub_serial_drivers/naviguider_imu.hpp"
#include "sub_serial_drivers/serial_node.hpp"

namespace naviguider = sub_serial_drivers::naviguider;
using sensor_msgs::msg::Imu;
using sub_serial_drivers::NaviGuiderImu;

TEST(NaviGuider, ParseLine) {
    // As the module sends it: ", " between fields, LF CR between lines.
    const auto gyro = naviguider::parse_line("\r246511934, 4, 0.0, 0.002131, 0.0, 3.000000");
    ASSERT_TRUE(gyro.has_value());
    EXPECT_EQ(gyro->ticks, 246511934.0);
    EXPECT_EQ(gyro->sensor, naviguider::GYROSCOPE);
    EXPECT_EQ(gyro->values[1], 0.002131);
    EXPECT_EQ(gyro->accuracy, 3.0);
    const auto orientation = naviguider::parse_line("246511934, 15, 0.06, -0.1, -0.84, 0.52, 0.0");
    ASSERT_TRUE(orientation.has_value());
    EXPECT_EQ(orientation->values[3], 0.52);
    for (const char* garbage : {
             "246511934, gyroscope, 0.0, 0.0, 0.0, 3",  // verbose
             "246511934, 254, 7, 1, 0",                 // a meta event
             "246511934, 4, 0.0, 0.0, 3",               // a value lost on the link
             // Two lines merged by lost bytes: the second's sensor ID would be 4 rad/s of pitch rate.
             "246511934, 4, 0.022246511950, 4, 0.000000, 0.002131, 0.000000, 3.000000",
             "246511934, 4, nan, 0.0, 0.0, 3",
             "junk",
         }) {
        EXPECT_FALSE(naviguider::parse_line(garbage).has_value()) << garbage;
    }
}

TEST(NaviGuider, Restarted) {
    const double second = naviguider::TICKS_PER_SECOND;
    EXPECT_FALSE(naviguider::restarted(100 * second, 100.02 * second, 0.0));
    EXPECT_TRUE(naviguider::restarted(100 * second, 0.5 * second, 0.0));
    // Its clock wraps.
    EXPECT_FALSE(naviguider::restarted(4294967000, 344, 0.0));
    // Its USB port was gone for 5 s, with or without its power.
    EXPECT_FALSE(naviguider::restarted(100 * second, 105 * second, 5.0));
    EXPECT_TRUE(naviguider::restarted(100 * second, 3 * second, 5.0));
    // Out of touch for longer than it had been up.
    EXPECT_TRUE(naviguider::restarted(10 * second, 28 * second, 30.0));
}

constexpr std::string_view GYRO = "1.0,4,0.1,0.2,0.3,3\n";
constexpr std::string_view ORIENTATION = "1.0,15,0.0,0.0,0.0,1.0,3\n";
constexpr std::string_view ACCEL = "1.0,1,0.0,0.0,9.8,3\n";

// The module's orientation at `ticks` of its clock, pitched 0.2 rad.
std::string orientation(int ticks, double yaw) {
    const double c = std::cos(yaw / 2.0);
    const double s = std::sin(yaw / 2.0);
    return std::format("{},15,{:.6f},{:.6f},{:.6f},{:.6f},0\n", ticks, -s * std::sin(0.1), c * std::sin(0.1),
                       s * std::cos(0.1), c * std::cos(0.1));
}

class NaviGuiderImuTest : public ::testing::Test {
   protected:
    void start(const std::vector<rclcpp::Parameter>& overrides = {}) {
        rig = std::make_unique<Rig<NaviGuiderImu>>(merged(
            {{"device", module.path()}, {"reconnect_period", 0.1}, {"max_sample_age", 0.2}, {"data_timeout", 30.0}},
            overrides));
        subscription =
            rig->peer->create_subscription<Imu>("imu/data", 10, [this](const Imu& msg) { received.add(msg); });
        // Connecting sets the module up and starts the sensors, the orientation last.
        ASSERT_TRUE(module.wait_for(starts_with("s 15,")));
        start_commands = module.log();
        connected();
        ASSERT_TRUE(eventually([this]() { return subscription->get_publisher_count() > 0; }));
    }

    // The driver drops everything for SETTLE_TIME after connecting, then the first line, as the end of one cut off.
    void connected() {
        std::this_thread::sleep_for(sub_serial_drivers::SETTLE_TIME + 50ms);
        module.send("\n");
        module.clear();
    }

    void TearDown() override {
        subscription.reset();
        rig.reset();
    }

    FakeDevice module{'\r'};
    std::unique_ptr<Rig<NaviGuiderImu>> rig;
    rclcpp::Subscription<Imu>::SharedPtr subscription;
    Inbox<Imu> received;
    std::vector<std::string> start_commands;
};

TEST_F(NaviGuiderImuTest, ConnectingSetsTheModuleUp) {
    ASSERT_NO_FATAL_FAILURE(start());
    // Non-verbose, no meta events, data shown; the accelerometer off by default.
    EXPECT_EQ(start_commands, (std::vector<std::string>{"M1", "V0", "J4", "m0", "D1", "s 1,0", "s 4,100", "s 15,50"}));
}

TEST_F(NaviGuiderImuTest, PublishesEachGyroSampleOnceAccelAndOrientationHaveReported) {
    ASSERT_NO_FATAL_FAILURE(start({{"accel_rate", 50}}));
    module.send(GYRO);
    std::this_thread::sleep_for(200ms);
    EXPECT_EQ(received.size(), 0u);
    // Two gyro samples, two messages.
    module.send(std::string(ACCEL) + std::string(ORIENTATION) + std::string(GYRO) + std::string(GYRO));
    ASSERT_TRUE(eventually([this]() { return received.size() == 2; }));
    const Imu msg = received.items()[0];
    EXPECT_DOUBLE_EQ(msg.angular_velocity.z, 0.3);
    EXPECT_DOUBLE_EQ(msg.orientation.w, 1.0);
    EXPECT_DOUBLE_EQ(msg.linear_acceleration.z, 9.8);
    EXPECT_GT(msg.orientation_covariance[0], 0.0);
    EXPECT_GT(msg.linear_acceleration_covariance[0], 0.0);
    // The second carries no new orientation or acceleration: marked not provided, so the EKF does not fuse it twice.
    const Imu again = received.items()[1];
    EXPECT_EQ(again.orientation_covariance[0], -1.0);
    EXPECT_EQ(again.linear_acceleration_covariance[0], -1.0);
    EXPECT_EQ(again.angular_velocity_covariance, naviguider::GYRO_COVARIANCE);
}

TEST_F(NaviGuiderImuTest, ASensorThatStopsStopsTheMessages) {
    ASSERT_NO_FATAL_FAILURE(start());
    module.send(std::string(ACCEL) + std::string(ORIENTATION) + std::string(GYRO));
    ASSERT_TRUE(eventually([this]() { return received.size() == 1; }));
    // The orientation goes quiet; the gyro and the accelerometer keep coming.
    std::this_thread::sleep_for(300ms);
    module.send(std::string(ACCEL) + std::string(GYRO));
    std::this_thread::sleep_for(200ms);
    EXPECT_EQ(received.size(), 1u);
    // The orientation is back.
    module.send(std::string(ORIENTATION) + std::string(ACCEL) + std::string(GYRO));
    EXPECT_TRUE(eventually([this]() { return received.size() == 2; }));
}

TEST_F(NaviGuiderImuTest, GarbageAndNonFiniteValuesAreIgnored) {
    ASSERT_NO_FATAL_FAILURE(start());
    module.send("junk\n1.0,15,nan,0.0,0.0,1.0,3\n" + std::string(ACCEL) + std::string(GYRO));
    std::this_thread::sleep_for(150ms);
    EXPECT_EQ(received.size(), 0u);
    // A gyro line short of its accuracy is not a gyro sample.
    module.send(std::string(ACCEL) + std::string(ORIENTATION) + "1.0,4,0.1,0.2,0.3\n");
    // Nor is one the gyro cannot have measured.
    module.send("1.0,4,0.1,40.0,0.3,3\n");
    std::this_thread::sleep_for(100ms);
    EXPECT_EQ(received.size(), 0u);
    // Nor is a quaternion that is not a rotation (a digit lost on the link) an orientation.
    std::this_thread::sleep_for(200ms);
    module.send("1.0,15,0.0,0.0,0.0,0.5,3\n" + std::string(GYRO));
    std::this_thread::sleep_for(100ms);
    EXPECT_EQ(received.size(), 0u);
    module.send(std::string(ACCEL) + std::string(ORIENTATION) + std::string(GYRO));
    EXPECT_TRUE(eventually([this]() { return received.size() == 1; }));
}

TEST_F(NaviGuiderImuTest, GyroAccuracySetsTheRateCovariance) {
    ASSERT_NO_FATAL_FAILURE(start());
    module.send(std::string(ACCEL) + std::string(ORIENTATION) + "1.0,4,0.1,0.2,0.3,3\n1.0,4,0.1,0.2,0.3,1\n");
    ASSERT_TRUE(eventually([this]() { return received.size() == 2; }));
    EXPECT_EQ(received.items()[0].angular_velocity_covariance, naviguider::GYRO_COVARIANCE);
    EXPECT_EQ(received.items()[1].angular_velocity_covariance, naviguider::GYRO_COVARIANCE_UNCALIBRATED);
}

TEST_F(NaviGuiderImuTest, ADisabledAccelerometerIsNotWaitedFor) {
    ASSERT_NO_FATAL_FAILURE(start());
    module.send(std::string(ORIENTATION) + std::string(GYRO));
    ASSERT_TRUE(eventually([this]() { return received.size() == 1; }));
    EXPECT_EQ(received.items()[0].linear_acceleration_covariance[0], -1.0);
    EXPECT_GT(received.items()[0].orientation_covariance[0], 0.0);
}

TEST_F(NaviGuiderImuTest, ASilentModuleIsRestarted) {
    ASSERT_NO_FATAL_FAILURE(start({{"data_timeout", 0.3}}));
    // Nothing comes back: the port is reopened and the sensors started again.
    ASSERT_TRUE(module.wait_for(starts_with("s 15,")));
    connected();
    module.send(std::string(ACCEL) + std::string(ORIENTATION) + std::string(GYRO));
    EXPECT_TRUE(eventually([this]() { return received.size() == 1; }));
}

TEST_F(NaviGuiderImuTest, TheHeadingCarriesOnAcrossAModuleRestart) {
    ASSERT_NO_FATAL_FAILURE(start());
    // Yaw, and the pitch it should always have.
    const auto yaw = [this](const std::string& lines, size_t messages) {
        module.send(lines + std::string(GYRO));
        EXPECT_TRUE(eventually([&]() { return received.size() == messages; }));
        const auto q = received.items().back().orientation;
        EXPECT_NEAR(2.0 * (q.w * q.y - q.z * q.x), std::sin(0.2), 1e-5);
        return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
    };
    EXPECT_NEAR(yaw(orientation(3200000, 2.0), 1), 2.0, 1e-5);
    // Its port loses power for a moment: the module's clock and heading start again.
    module.unplug();
    module.plug();
    ASSERT_TRUE(module.wait_for(starts_with("s 15,")));
    connected();
    EXPECT_NEAR(yaw(orientation(15360, 0.5) + orientation(16000, 0.5), 2), 2.0, 1e-5);
    EXPECT_NEAR(yaw(orientation(16640, 0.8), 3), 2.3, 1e-5);
    // Again, without the port noticing.
    EXPECT_NEAR(yaw(orientation(640, -1.0) + orientation(1280, -1.0), 4), 2.3, 1e-5);
    EXPECT_NEAR(yaw(orientation(1920, -1.1), 5), 2.2, 1e-5);
}

TEST_F(NaviGuiderImuTest, ATimestampThatLostDigitsIsNoRestart) {
    ASSERT_NO_FATAL_FAILURE(start());
    module.send(orientation(3200000, 1.0) + std::string(GYRO));
    // 3200640 without a digit, while turning.
    module.send(orientation(320064, 1.1) + std::string(GYRO));
    module.send(orientation(3201280, 1.2) + std::string(GYRO));
    ASSERT_TRUE(eventually([this]() { return received.size() == 3; }));
    // That one is left out, and the heading stays the module's.
    EXPECT_EQ(received.items()[1].orientation_covariance[0], -1.0);
    const auto q = received.items()[2].orientation;
    EXPECT_NEAR(std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)), 1.2, 1e-5);
}
