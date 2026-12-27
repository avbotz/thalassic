// The simulated IMU, DVL and depth sensor, for a vehicle in any attitude: what they say of it is so, in the vehicle's
// frames, but for what a run's errors put in.
//
// Stonefish's world is north, east, down. Its base_link_ned has x to the right, y back and z down, and the DVL has x
// ahead, y to the right and z down.

#include "stonefish.hpp"

#include <algorithm>
#include <numbers>
#include <random>

#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/fluid_pressure.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/range.hpp>
#include <stonefish_ros2/msg/dvl.hpp>

#include "sub_sim_sensors/sim_dvl_remapper.hpp"
#include "sub_sim_sensors/sim_imu_remapper.hpp"
#include "sub_sim_sensors/sim_pressure_to_depth.hpp"

using namespace sub_sim_sensors;

using Eigen::AngleAxisd;
using Eigen::Matrix3d;
using Eigen::Quaterniond;
using Eigen::Vector3d;
using geometry_msgs::msg::TwistWithCovarianceStamped;
using nav_msgs::msg::Odometry;
using sensor_msgs::msg::FluidPressure;
using sensor_msgs::msg::Imu;
using sensor_msgs::msg::Range;
using stonefish_ros2::msg::DVL;

namespace {

constexpr double PI = std::numbers::pi;

// The axes of a frame, as rows, in the one that a vector is given in.
Matrix3d axes(const Vector3d& x, const Vector3d& y, const Vector3d& z) {
    Matrix3d rows;
    rows << x.transpose(), y.transpose(), z.transpose();
    return rows;
}

const Vector3d EAST = Vector3d::UnitX(), NORTH = Vector3d::UnitY(), UP = Vector3d::UnitZ();
const Vector3d AHEAD = Vector3d::UnitX(), LEFT = Vector3d::UnitY();
const Matrix3d TO_NED = axes(NORTH, EAST, -UP);              // of the world
const Matrix3d TO_BASE_LINK_NED = axes(-LEFT, -AHEAD, -UP);  // of the vehicle

class Chance {
   public:
    explicit Chance(unsigned seed) : random_(seed) {}
    double operator()(double most) { return std::uniform_real_distribution<double>(-most, most)(random_); }
    Vector3d vector(double most) { return {(*this)(most), (*this)(most), (*this)(most)}; }
    Quaterniond attitude() {
        return AngleAxisd((*this)(PI), UP) * AngleAxisd((*this)(1.4), LEFT) * AngleAxisd((*this)(PI), AHEAD);
    }

   private:
    std::mt19937 random_;
};

// What Stonefish's IMU says of an attitude, in the world, and of rates and an acceleration in the vehicle.
Imu simulated(const Quaterniond& attitude, const Vector3d& rates, const Vector3d& acceleration) {
    Imu msg;
    msg.orientation = message(Quaterniond(TO_NED * attitude.toRotationMatrix() * TO_BASE_LINK_NED.transpose()));
    msg.angular_velocity = message(TO_BASE_LINK_NED * rates);
    msg.linear_acceleration = message(TO_BASE_LINK_NED * acceleration);
    return msg;
}

double yaw_of(const Quaterniond& q) {
    const Vector3d nose = q * AHEAD;
    return std::atan2(nose.y(), nose.x());
}

}  // namespace

TEST_F(Stonefish, TheImuSaysHowTheVehicleLiesAndTurns) {
    start<SimIMURemapper>({{"imu_link", "marlin/imu_link"}});
    const auto heard = hear<Imu>("imu/data");
    Chance chance(1);
    for (int k = 0; k < 200; ++k) {
        const Quaterniond attitude = chance.attitude();
        const Vector3d rates = chance.vector(2.0), acceleration = chance.vector(12.0);
        Imu msg = simulated(attitude, rates, acceleration);
        msg.header.stamp = now();
        msg.angular_velocity_covariance[0] = 0.5;
        heard->clear();
        say("sim/imu", msg);
        ASSERT_EQ(heard->size(), 1U);
        const Imu& imu = heard->front();
        ASSERT_LT(quaternion(imu.orientation).angularDistance(attitude), 1e-6);
        ASSERT_LT((vector(imu.angular_velocity) - rates).norm(), 1e-9);
        ASSERT_LT((vector(imu.linear_acceleration) - acceleration).norm(), 1e-9);
        ASSERT_EQ(imu.header.frame_id, "marlin/imu_link");
        ASSERT_EQ(imu.header.stamp, msg.header.stamp);
        ASSERT_EQ(imu.angular_velocity_covariance[0], 0.5);
        run(0.01);
    }
}

// However it turned: with every turn by a share of that, and by itself all the time. How it is tilted stays right.
TEST_F(Stonefish, WhatTheGyroGetsWrongAddsUpInTheHeading) {
    constexpr double SCALE = -0.003;
    constexpr double DRIFT = 0.002;  // [rad/s]
    start<SimIMURemapper>({{"gyro_scale", SCALE}, {"gyro_drift", DRIFT}});
    const auto heard = hear<Imu>("imu/data");
    Chance chance(2);
    double yaw = chance(PI), rate = 0.0, turned = 0.0;
    const rclcpp::Time began = now();
    for (int k = 0; k < 1500; ++k) {
        const double tilt = 0.3 * std::sin(0.01 * k);
        const Quaterniond attitude(AngleAxisd(yaw, UP) * AngleAxisd(tilt, LEFT));
        Imu msg = simulated(attitude, {0.0, 0.0, rate}, Vector3d::Zero());
        msg.header.stamp = now();
        heard->clear();
        say("sim/imu", msg);
        const Quaterniond said = quaternion(heard->back().orientation);
        const double off = std::remainder(yaw_of(said) - yaw, 2.0 * PI);
        ASSERT_NEAR(off, SCALE * turned + DRIFT * (now() - began).seconds(), 1e-6) << k;
        ASSERT_NEAR((said * AHEAD).z(), (attitude * AHEAD).z(), 1e-9);
        ASSERT_NEAR(heard->back().angular_velocity.z, (1.0 + SCALE) * rate + DRIFT, 1e-9);
        rate = k < 1000 ? 6.0 : chance(20.0);  // [rad/s] many turns to the left, then to and fro
        run(0.01);
        yaw += rate * 0.01;
        turned += rate * 0.01;
    }
    refuse<SimIMURemapper>({{"gyro_drift", NAN}});
}

// A sensor whose mount is turned clockwise has what is straight ahead to its left.
TEST_F(Stonefish, TheDvlIsOffByItsScaleAndItsMount) {
    constexpr double SCALE = 0.01;
    constexpr double TURN = 0.1;  // [rad]
    const auto velocities = [&] {
        start<SimDVLRemapper>({{"scale", SCALE}, {"turn", TURN}, {"dvl_link", "marlin/dvl_link"}});
        return hear<TwistWithCovarianceStamped>("dvl/velocity");
    }();
    const auto altitudes = hear<Range>("altitude");
    Chance chance(3);
    for (int k = 0; k < 50; ++k) {
        const Vector3d velocity = chance.vector(1.0);
        DVL msg;
        msg.header.stamp = now();
        msg.velocity = message(velocity);
        msg.altitude = k % 5 == 0 ? -1.0 : 2.0 + chance(1.9);  // -1: it does not see the bottom
        std::ranges::generate(msg.velocity_covariance, [i = 0]() mutable { return 1e-3 * ++i; });
        msg.velocity_covariance[8] = 0.0;
        velocities->clear();
        altitudes->clear();
        say("sim/dvl", msg);
        ASSERT_EQ(velocities->size(), msg.altitude < 0.0 ? 0U : 1U);
        ASSERT_EQ(altitudes->size(), velocities->size());
        if (!velocities->empty()) {
            const TwistWithCovarianceStamped& said = velocities->front();
            const Vector3d expected = (1.0 + SCALE) * (AngleAxisd(TURN, Vector3d::UnitZ()).inverse() * velocity);
            ASSERT_LT((vector(said.twist.twist.linear) - expected).norm(), 1e-9);
            ASSERT_EQ(said.header.frame_id, "marlin/dvl_link");
            ASSERT_EQ(said.header.stamp, msg.header.stamp);
            ASSERT_NEAR(said.twist.covariance[0], 1e-3, 1e-12);
            ASSERT_NEAR(said.twist.covariance[8], 6e-3, 1e-12);  // y to z
            ASSERT_GT(said.twist.covariance[14], 0.0);           // the EKF would take it for perfect
            ASSERT_NEAR(altitudes->front().range, msg.altitude, 1e-6);
            ASSERT_GT(altitudes->front().max_range, 10.0F);
        }
        run(0.01);
    }
    refuse<SimDVLRemapper>({{"gaps", 20.0}, {"gap", 3.0}});
    refuse<SimDVLRemapper>({{"turn", NAN}});
}

// Twice a minute for three seconds, over ten minutes at 5 Hz for each seed.
TEST_F(Stonefish, TheDvlLosesTheBottomNowAndThen) {
    const auto missing = [&](const int seed) {
        start<SimDVLRemapper>({{"gaps", 2.0}, {"gap", 3.0}, {"seed", seed}});
        const auto heard = hear<Range>("altitude", rclcpp::QoS(3001));
        std::vector<int> missing;
        for (int k = 0; k <= 3000; ++k) {
            const std::size_t before = heard->size();
            DVL msg;
            msg.header.stamp = rclcpp::Time(static_cast<std::int64_t>(k) * 200'000'000);
            say("sim/dvl", msg);
            if (heard->size() == before) {
                missing.push_back(k);
            }
        }
        return missing;
    };
    int gaps = 0;
    std::size_t readings = 0;
    std::vector<std::vector<int>> all;
    for (const int seed : {1, 2, 3, 1}) {
        all.push_back(missing(seed));
        for (std::size_t i = 0; i < all.back().size(); ++i) {
            gaps += i == 0 || all.back()[i] != all.back()[i - 1] + 1;
        }
        readings += all.back().size();
    }
    EXPECT_NEAR(gaps, 80, 24);
    EXPECT_NEAR(readings * 0.2 / gaps, 3.0, 0.2);
    EXPECT_EQ(all[0], all[3]);
    EXPECT_NE(all[0], all[1]);
}

// The sensor sits above and behind base_link. How far above depends on the attitude, which is the latest estimate's.
TEST_F(Stonefish, TheDepthIsBaseLinksHoweverItLies) {
    const Vector3d sensor(-0.34, 0.02, 0.19);
    start<SimPressureToDepth>({{"sensor_position", std::vector<double>(sensor.begin(), sensor.end())},
                               {"z_variance", 0.0004},
                               {"frame_id", "marlin/odom"},
                               {"child_frame_id", "marlin/base_link"}});
    const auto heard = hear<Odometry>("odometry/depth", rclcpp::SensorDataQoS());
    const auto z_with_the_sensor_at = [&](double z) {
        FluidPressure msg;
        msg.header.stamp = now();
        msg.fluid_pressure = 1000.0 * 9.81 * std::max(0.0, -z);  // [Pa] as Stonefish has it: none in the air
        heard->clear();
        say("sim/pressure", msg);
        EXPECT_EQ(heard->size(), 1U);
        return heard->empty() ? NAN : heard->front().pose.pose.position.z;
    };
    const auto estimate = [&](const Quaterniond& attitude) {
        Odometry msg;
        msg.header.stamp = now();
        msg.pose.pose.orientation = message(attitude);
        say("odometry/filtered", msg);
    };
    EXPECT_NEAR(z_with_the_sensor_at(-1.0), -1.19, 1e-6) << "level until there is an estimate";
    Chance chance(4);
    for (int k = 0; k < 100; ++k) {
        const Quaterniond attitude = chance.attitude();
        const double z = -2.5 + chance(1.5);
        estimate(attitude);
        run(0.3);
        ASSERT_NEAR(z_with_the_sensor_at(z + (attitude * sensor).z()), z, 1e-6);
    }
    EXPECT_EQ(heard->front().header.frame_id, "marlin/odom");
    EXPECT_EQ(heard->front().child_frame_id, "marlin/base_link");
    EXPECT_NEAR(heard->front().pose.covariance[14], 0.0004, 1e-12);
    run(0.3);
    EXPECT_NEAR(z_with_the_sensor_at(-1.0), -1.19, 1e-6) << "the estimate is too old";
    estimate(Quaterniond(NAN, 0.0, 0.0, 1.0));  // which the EKF would never get rid of again
    EXPECT_NEAR(z_with_the_sensor_at(-1.0), -1.19, 1e-6);
    EXPECT_NEAR(z_with_the_sensor_at(0.1), -0.19, 1e-6) << "out of the water";
    refuse<SimPressureToDepth>({{"sensor_position", std::vector<double>{1.0}}});
}
