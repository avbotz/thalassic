#include "stonefish.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/fluid_pressure.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <sub_control_interfaces/msg/thruster_command.hpp>
#include <sub_driver_interfaces/srv/launch_torpedo.hpp>
#include <sub_driver_interfaces/srv/set_dropper.hpp>
#include <sub_driver_interfaces/srv/set_grabber.hpp>

using nav_msgs::msg::Odometry;
using sensor_msgs::msg::FluidPressure;
using sensor_msgs::msg::JointState;
using std_msgs::msg::Bool;
using std_msgs::msg::Float64MultiArray;
using sub_control_interfaces::msg::ThrusterCommand;
using sub_driver_interfaces::srv::LaunchTorpedo;
using sub_driver_interfaces::srv::SetDropper;
using sub_driver_interfaces::srv::SetGrabber;

using Eigen::AngleAxisd;
using Eigen::Quaterniond;
using Eigen::Vector3d;

namespace {

constexpr double SERVO_TIME = 1.0;  // [s]

LaunchTorpedo::Request torpedo(int id, bool open = true) {
    return LaunchTorpedo::Request().set__torpedo_id(id).set__open(open);
}

SetDropper::Request dropper(int id, bool open = true) {
    return SetDropper::Request().set__dropper_id(id).set__open(open);
}

}

// The servo must never pass tube 0 on its way to tube 1 while torpedo 0 is in there.
TEST_F(Stonefish, TheShooterOpensTheTubesInTheirOrder) {
    std::mt19937 random(1);
    for (int round = 0; round < 6; ++round) {
        bool torpedo_0_loaded = true;
        start({{"robot", "marlin"}});
        const auto servo = hear<JointState>("sim/joint_setpoints");
        std::string story;
        for (int k = 0; k < 8; ++k) {
            const int id = static_cast<int>(random() % 3);
            const bool open = random() % 4 != 0;
            story += (open ? " open " : " close ") + std::to_string(id);
            servo->clear();
            const Answer answer = ask<LaunchTorpedo>("launch_torpedo", torpedo(id, open));
            const bool refused = id == 2 || (open && id == 1 && torpedo_0_loaded);
            EXPECT_EQ(answer.success, !refused) << story << ": " << answer.message;
            EXPECT_NEAR(answer.after, refused ? 0.0 : SERVO_TIME, 0.03) << story;
            ASSERT_EQ(servo->size(), refused ? 0U : 1U) << story;
            if (!refused) {
                EXPECT_EQ(servo->front().name, std::vector<std::string>{"marlin/shooter_joint"});
                EXPECT_NEAR(servo->front().position.at(0), !open ? 0.0 : id == 0 ? 0.61 : 1.57, 1e-9) << story;
                torpedo_0_loaded = torpedo_0_loaded && !open;
            }
        }
    }
}

TEST_F(Stonefish, TheGateTurnsOneWayForEachMarker) {
    start({{"robot", "marlin"}});
    const auto gate = hear<JointState>("sim/joint_setpoints");
    for (const auto& [id, open, angle] : {std::tuple{0, true, -0.785}, {1, true, 0.785}, {1, false, 0.0}}) {
        gate->clear();
        const Answer answer = ask<SetDropper>("set_dropper", dropper(id, open));
        EXPECT_TRUE(answer.success) << answer.message;
        EXPECT_NEAR(answer.after, SERVO_TIME, 0.03);
        ASSERT_EQ(gate->size(), 1U);
        EXPECT_EQ(gate->front().name, std::vector<std::string>{"marlin/dropper_joint"});
        EXPECT_NEAR(gate->front().position.at(0), angle, 1e-9) << id;
    }
    gate->clear();
    EXPECT_FALSE(ask<SetDropper>("set_dropper", dropper(2)).success);
    EXPECT_TRUE(gate->empty());
}

TEST_F(Stonefish, TheJawsCloseTowardsEachOther) {
    start({{"robot", "marlin"}});
    const auto jaws = hear<JointState>("sim/joint_setpoints");
    for (const bool open : {false, true}) {
        jaws->clear();
        const Answer answer = ask<SetGrabber>("set_grabber", SetGrabber::Request().set__open(open));
        EXPECT_TRUE(answer.success) << answer.message;
        EXPECT_NEAR(answer.after, SERVO_TIME, 0.03);
        ASSERT_EQ(jaws->size(), 1U);
        EXPECT_EQ(jaws->front().name,
                  (std::vector<std::string>{"marlin/left_grabber_joint", "marlin/right_grabber_joint"}));
        const double angle = open ? 0.0 : 1.45;
        EXPECT_EQ(std::vector<double>(jaws->front().position), (std::vector<double>{angle, -angle}));
    }
}

TEST_F(Stonefish, TheKillSwitchReleasesOnlyAfterTheEscsHaveStarted) {
    const rclcpp::QoS latched = rclcpp::QoS(1).transient_local();
    std::mt19937 random(3);
    std::exponential_distribution<double> pause(1.0 / 1.5);
    start();
    bool killed = true;
    double released_at = 6.0;  // [s]
    double next = 1.0;
    double t = 0.01;
    const auto heard = hear<Bool>("kill_switch", latched);
    await([&] { return !heard->empty(); }, "the latched state");
    for (int changes = 0; t < 60.0; t += 0.05) {
        killed = heard->back().data;
        // What is said in the tick in which it changes may come before or after
        if (std::fabs(t - released_at) > 0.06) {
            ASSERT_EQ(killed, t < released_at) << "after " << t << " s and " << changes << " changes";
        }
        if (t > next) {
            const bool kill = random() % 3 == 0;
            say("sim/kill_switch", Bool().set__data(kill));
            if (t > 6.1) {
                const bool was_free = t > released_at;
                released_at = kill ? std::numeric_limits<double>::infinity() : was_free ? released_at : t + 3.0;
                ++changes;
            }
            next = t + 0.2 + pause(random);
        }
        run(0.05);
    }
    const auto late = hear<Bool>("kill_switch", latched);
    await([&] { return !late->empty(); }, "the latched state");
    EXPECT_EQ(late->back().data, killed);
}

TEST_F(Stonefish, ThrustersPushAsTheyAreToldUntilNobodyTellsThem) {
    std::vector<double> worth(8, 1.0);
    start({{"effectiveness", worth}});
    const auto heard = hear<Float64MultiArray>("sim/thruster_setpoints");
    const auto tell = [&](const std::array<double, 8>& command, double late = 0.0) {
        ThrusterCommand msg;
        msg.header.stamp = now() - rclcpp::Duration::from_seconds(late);
        msg.command = command;
        heard->clear();
        say("control/thrusters", msg);
    };
    run(1.0);
    std::mt19937 random(4);
    std::uniform_real_distribution<double> any(-1.5, 1.5);
    for (int k = 0; k < 50; ++k) {
        std::array<double, 8> command{};
        std::ranges::generate(command, [&] { return any(random); });
        command[k % 8] =
            k % 2 == 0 ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
        tell(command, 0.4);
        ASSERT_EQ(heard->size(), 1U);
        for (int i = 0; i < 8; ++i) {
            const double expected = i == k % 8 ? 0.0 : worth[i] * std::min(1.0, std::max(-1.0, command[i]));
            ASSERT_NEAR(heard->front().data.at(i), expected, 1e-12) << i;
        }
        if (k % 10 == 9) {
            worth[k % 8] = 0.1 * (k / 10);
            EXPECT_TRUE(sub_low->set_parameter({"effectiveness", worth}).successful);
        }
    }
    for (const std::vector<double>& wrong : {std::vector<double>(7, 1.0), std::vector<double>(8, 1.1)}) {
        EXPECT_FALSE(sub_low->set_parameter({"effectiveness", wrong}).successful);
        refuse({{"effectiveness", wrong}});
    }

    tell({1, 1, 1, 1, 1, 1, 1, 1});
    heard->clear();
    run(0.45);
    EXPECT_TRUE(heard->empty()) << "it stops too early";
    run(0.2);
    ASSERT_EQ(heard->size(), 1U) << "it stops too late, or more than once";
    EXPECT_EQ(heard->front().data, std::vector<double>(8, 0.0));
    tell({1, 1, 1, 1, 1, 1, 1, 1}, 0.55);
    run(1.0);
    EXPECT_TRUE(heard->empty()) << "it takes a command that is too old";
}

TEST_F(Stonefish, TheDepthIsBaseLinksHoweverItLies) {
    const Vector3d sensor(-0.34, 0.02, 0.19);
    start({{"depth_sensor_position", std::vector<double>(sensor.begin(), sensor.end())},
           {"depth_z_variance", 0.0004},
           {"depth_frame_id", "marlin/odom"},
           {"depth_child_frame_id", "marlin/base_link"}});
    const auto heard = hear<Odometry>("odometry/depth", rclcpp::SensorDataQoS());
    const auto z_with_the_sensor_at = [&](double z) {
        FluidPressure msg;
        msg.header.stamp = now();
        msg.fluid_pressure = 1000.0 * 9.81 * std::max(0.0, -z);  // [Pa]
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
    std::mt19937 random(4);
    const auto any = [&random](double most) { return std::uniform_real_distribution(-most, most)(random); };
    for (int k = 0; k < 100; ++k) {
        const Quaterniond attitude(AngleAxisd(any(3.1), Vector3d::UnitZ()) * AngleAxisd(any(1.4), Vector3d::UnitY()) *
                                   AngleAxisd(any(3.1), Vector3d::UnitX()));
        const double z = -2.5 + any(1.5);
        estimate(attitude);
        run(0.3);
        ASSERT_NEAR(z_with_the_sensor_at(z + (attitude * sensor).z()), z, 1e-6);
    }
    EXPECT_EQ(heard->front().header.frame_id, "marlin/odom");
    EXPECT_EQ(heard->front().child_frame_id, "marlin/base_link");
    EXPECT_NEAR(heard->front().pose.covariance[14], 0.0004, 1e-12);
    run(0.3);
    EXPECT_NEAR(z_with_the_sensor_at(-1.0), -1.19, 1e-6) << "the estimate is too old";
    estimate(Quaterniond(NAN, 0.0, 0.0, 1.0));
    EXPECT_NEAR(z_with_the_sensor_at(-1.0), -1.19, 1e-6);
    EXPECT_NEAR(z_with_the_sensor_at(0.1), -0.19, 1e-6) << "out of the water";
    refuse({{"depth_sensor_position", std::vector<double>{1.0}}});
}
