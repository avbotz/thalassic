// The NaviGuider driver against a pretend module on a pseudo-terminal, which turns, sends rubbish, and loses its power.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <format>
#include <memory>
#include <random>
#include <string>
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

class NaviGuiderTest : public ::testing::Test {
   protected:
    void start(const std::vector<rclcpp::Parameter>& overrides = {}) {
        rig = std::make_unique<Rig<NaviGuiderImu>>(
            merged({{"device", module.path()}, {"reconnect_period", 0.1}, {"data_timeout", 30.0}}, overrides));
        subscription =
            rig->peer->create_subscription<Imu>("imu/data", 100, [this](const Imu& msg) { received.add(msg); });
        ASSERT_NO_FATAL_FAILURE(set_up());
        ASSERT_TRUE(eventually([this]() { return subscription->get_publisher_count() > 0; }));
    }
    // Whenever the driver connects it sets the module up, the orientation last. Then it drops everything for
    // SETTLE_TIME, and the first line, as the end of one cut off.
    void set_up() {
        ASSERT_TRUE(module.wait_for(starts_with("s 15,")));
        commands = module.log();
        std::this_thread::sleep_for(sub_serial_drivers::SETTLE_TIME + 50ms);
        module.send("\n");
        module.clear();
    }
    void TearDown() override {
        subscription.reset();
        rig.reset();
    }

    // As the module sends them: ", " between fields, LF CR between lines.
    std::string gyro(double z = 0.3, int accuracy = 3) {
        return std::format("\r{}, 4, 0.1, 0.2, {:.6f}, {}.000000\n", ticks += 320, z, accuracy);
    }
    std::string orientation(double yaw) {  // pitched by 0.2 rad
        const double c = std::cos(yaw / 2.0);
        const double s = std::sin(yaw / 2.0);
        return std::format("\r{}, 15, {:.7f}, {:.7f}, {:.7f}, {:.7f}, 0.0\n", ticks += 320, -s * std::sin(0.1),
                           c * std::sin(0.1), s * std::cos(0.1), c * std::cos(0.1));
    }
    // The message that comes of these lines and a reading of the gyro.
    Imu after(const std::string& lines) {
        const size_t before = received.size();
        module.send(lines + gyro());
        EXPECT_TRUE(eventually([&]() { return received.size() > before; }));
        return received.items().back();
    }

    FakeDevice module{'\r'};
    std::int64_t ticks{3'200'000};
    std::unique_ptr<Rig<NaviGuiderImu>> rig;
    rclcpp::Subscription<Imu>::SharedPtr subscription;
    Inbox<Imu> received;
    std::vector<std::string> commands;
};

TEST_F(NaviGuiderTest, PassesOnEveryReadingAndNothingElse) {
    ASSERT_NO_FATAL_FAILURE(start());
    // Non-verbose, no meta events, data shown, no accelerometer: nothing that would crowd the link
    EXPECT_EQ(commands, (std::vector<std::string>{"M1", "V0", "J4", "m0", "D1", "s 1,0", "s 4,100", "s 15,50"}));
    const std::vector<std::string> rubbish = {
        "junk\n",
        "1000, gyroscope, 0.0, 0.0, 0.0, 3\n",                         // verbose
        "1000, 254, 7, 1, 0\n",                                        // a meta event
        "1000, 4, 0.0, 0.0, 3\n",                                      // a value lost on the link
        "1000, 4, 0.022246511950, 4, 0.0, 0.002131, 0.0, 3.000000\n",  // two lines in one
        "1000, 4, nan, 0.0, 0.0, 3\n",
        "1000, 4, 0.1, 40.0, 0.3, 3\n",       // faster than it can measure
        "1000, 15, 0.0, 0.0, 0.0, 0.5, 3\n",  // no rotation
        std::string(3000, 'x') + "\n",
    };
    std::string lines = orientation(1.0);
    for (int k = 0; k < 90; ++k) {
        lines += rubbish[k % rubbish.size()] + gyro(0.001 * k, k % 4);
        if (k == 44) {
            lines += orientation(1.0);
        }
        if (k % 9 == 8) {
            module.send(lines);
            lines.clear();
            ASSERT_TRUE(eventually([&]() { return received.size() == static_cast<size_t>(k) + 1; })) << k;
        }
    }
    const std::vector<Imu> messages = received.items();
    for (int k = 0; k < 90; ++k) {
        EXPECT_NEAR(messages[k].angular_velocity.z, 0.001 * k, 1e-6);
        EXPECT_EQ(messages[k].angular_velocity_covariance,
                  k % 4 >= 2 ? naviguider::GYRO_COVARIANCE : naviguider::GYRO_COVARIANCE_UNCALIBRATED);
        // An orientation is given once, or the EKF would count it twice.
        EXPECT_EQ(messages[k].orientation_covariance[0] > 0.0, k == 0 || k == 45) << k;
        EXPECT_EQ(messages[k].linear_acceleration_covariance[0], -1.0);
    }
}

TEST_F(NaviGuiderTest, SaysNothingWithoutAnOrientation) {
    ASSERT_NO_FATAL_FAILURE(start());
    module.send(gyro(0.1) + orientation(0.0) + gyro(0.2));
    ASSERT_TRUE(eventually([this]() { return received.size() == 1; }));
    EXPECT_DOUBLE_EQ(received.items()[0].angular_velocity.z, 0.2);
    // It goes quiet, while the gyro keeps coming.
    std::this_thread::sleep_for(300ms);
    module.send(gyro(0.3) + orientation(0.0) + gyro(0.4));
    ASSERT_TRUE(eventually([this]() { return received.size() == 2; }));
    EXPECT_DOUBLE_EQ(received.items()[1].angular_velocity.z, 0.4);
}

// The module forgets its heading whenever it loses its power. The vehicle must not.
TEST_F(NaviGuiderTest, TheHeadingCarriesOnWhateverHappensToTheModule) {
    ASSERT_NO_FATAL_FAILURE(start());
    std::mt19937 random(6);
    std::uniform_real_distribution<double> turn(-1.5, 1.5);
    double vehicle = 2.0;  // its heading
    double module_yaw = 2.0;
    for (int k = 0; k < 12; ++k) {
        if (k % 4 == 1) {  // its port is gone for a moment
            module.unplug();
            module.plug();
            ASSERT_NO_FATAL_FAILURE(set_up());
            ticks = 64000;
            module_yaw = turn(random);
        } else if (k % 4 == 2) {  // it restarts without the port noticing
            ticks = 0;
            module_yaw = turn(random);
        } else {
            ticks += 32000;
            const double by = turn(random);
            vehicle += by;
            module_yaw += by;
        }
        const Imu msg = after(orientation(module_yaw) + orientation(module_yaw));
        const auto& q = msg.orientation;
        const double yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        EXPECT_NEAR(std::remainder(yaw - vehicle, 2.0 * M_PI), 0.0, 1e-4) << k;
        EXPECT_NEAR(std::asin(2.0 * (q.w * q.y - q.z * q.x)), 0.2, 1e-4) << k;  // gravity's, which it does not forget
    }
}

TEST_F(NaviGuiderTest, OnlyAModuleThatSaysNothingUsefulIsSetUpAgain) {
    ASSERT_NO_FATAL_FAILURE(start({{"data_timeout", 0.4}}));
    const auto set_up_again = [this](const std::function<std::string()>& says) {
        module.clear();
        for (int k = 0; k < 16 && module.log().empty(); ++k) {
            module.send(says());
            module.read_for(50ms);
        }
        return !module.log().empty();
    };
    EXPECT_FALSE(set_up_again([this]() { return orientation(0.0) + gyro(); }));
    // Without one of the two there is nothing to publish.
    EXPECT_TRUE(set_up_again([this]() { return orientation(0.0); }));
    ASSERT_NO_FATAL_FAILURE(set_up());
    EXPECT_TRUE(set_up_again([this]() { return gyro(); }));
}
