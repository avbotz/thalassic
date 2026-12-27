// The simulated kill switch, thrusters, torpedoes, markers and gripper, used in any order: what leaves the vehicle and
// when, and that they answer as sub_low does.

#include "stonefish.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <random>

#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <sub_control_interfaces/msg/thruster_command.hpp>
#include <sub_driver_interfaces/srv/launch_torpedo.hpp>
#include <sub_driver_interfaces/srv/set_dropper.hpp>
#include <sub_driver_interfaces/srv/set_grabber.hpp>

#include "sub_sim_sensors/sim_dropper.hpp"
#include "sub_sim_sensors/sim_grabber.hpp"
#include "sub_sim_sensors/sim_kill_switch.hpp"
#include "sub_sim_sensors/sim_thrusters.hpp"
#include "sub_sim_sensors/sim_torpedo_launcher.hpp"

using namespace sub_sim_sensors;

using std_msgs::msg::Bool;
using std_msgs::msg::Float64;
using std_msgs::msg::Float64MultiArray;
using sub_control_interfaces::msg::ThrusterCommand;
using sub_driver_interfaces::srv::LaunchTorpedo;
using sub_driver_interfaces::srv::SetDropper;
using sub_driver_interfaces::srv::SetGrabber;

namespace {

constexpr double SERVO_TIME = 1.0;    // [s] sub_low's, from a request to its answer
constexpr double OPENING_TIME = 0.2;  // [s] until it has turned as far as what it lets go of

LaunchTorpedo::Request torpedo(int id, bool open = true) {
    return LaunchTorpedo::Request().set__torpedo_id(id).set__open(open);
}

SetDropper::Request dropper(int id, bool open = true) {
    return SetDropper::Request().set__dropper_id(id).set__open(open);
}

std::string glue_of(const std::string& body, int id) { return "sim/" + body + "_" + std::to_string(id) + "/glue"; }

}  // namespace

// Whatever is asked for: a torpedo leaves once, pushed once, and never the second before the first, as one servo passes
// both tubes on its way.
TEST_F(Stonefish, TorpedoesLeaveOnceAndInTheServosOrder) {
    std::mt19937 random(1);
    for (int round = 0; round < 6; ++round) {
        glues.clear();
        std::array<bool, 2> loaded{true, true};
        std::array<Glue*, 2> held{&glue(glue_of("torpedo", 0)), &glue(glue_of("torpedo", 1))};
        start<SimTorpedoLauncher>();
        const std::array pushes{hear<Float64>("sim/torpedo_0/force"), hear<Float64>("sim/torpedo_1/force")};
        std::string story;
        for (int k = 0; k < 8; ++k) {
            const int id = static_cast<int>(random() % 3);
            const bool open = random() % 4 != 0;
            story += (open ? " open " : " close ") + std::to_string(id);
            const double asked = now().seconds();
            const Answer answer = ask<LaunchTorpedo>("launch_torpedo", torpedo(id, open));
            const bool refused = id == 2 || (open && id == 1 && loaded[0]);
            EXPECT_EQ(answer.success, !refused) << story << ": " << answer.message;
            EXPECT_NEAR(answer.after, refused ? 0.0 : SERVO_TIME, 0.03) << story;
            if (open && !refused && loaded[id]) {
                loaded[id] = false;
                EXPECT_NEAR(held[id]->asked_at - asked, OPENING_TIME, 0.03) << story;
            }
            for (const int i : {0, 1}) {
                ASSERT_EQ(held[i]->holds, loaded[i]) << story;
                ASSERT_EQ(held[i]->asked, loaded[i] ? 0 : 1) << story;
                ASSERT_EQ(pushes[i]->size(), loaded[i] ? 0U : 1U) << story;
                EXPECT_TRUE(loaded[i] || pushes[i]->front().data > 0.0) << story;
            }
        }
    }
}

// The gate turns first, and lets go of the one marker above it.
TEST_F(Stonefish, AMarkerFallsOnceItsGateHasTurned) {
    std::mt19937 random(2);
    for (int round = 0; round < 6; ++round) {
        glues.clear();
        std::array<Glue*, 2> held{&glue(glue_of("dropper_ball", 0)), &glue(glue_of("dropper_ball", 1))};
        std::array<bool, 2> loaded{true, true};
        start<SimDropper>({{"joint_name", "gate"}});
        const auto gate = hear<sensor_msgs::msg::JointState>("sim/joint_setpoints");
        for (int k = 0; k < 8; ++k) {
            const int id = static_cast<int>(random() % 3);
            const bool open = random() % 4 != 0;
            gate->clear();
            const double asked = now().seconds();
            const Answer answer = ask<SetDropper>("set_dropper", dropper(id, open));
            EXPECT_EQ(answer.success, id < 2) << answer.message;
            EXPECT_NEAR(answer.after, id < 2 ? SERVO_TIME : 0.0, 0.03);
            ASSERT_EQ(gate->size(), id < 2 ? 1U : 0U);
            if (id < 2) {
                EXPECT_EQ(gate->front().name, std::vector<std::string>{"gate"});
                EXPECT_NEAR(gate->front().position.at(0), open ? 1.5 : 0.0, 1e-9);
            }
            if (open && id < 2 && loaded[id]) {
                loaded[id] = false;
                EXPECT_NEAR(held[id]->asked_at - asked, OPENING_TIME, 0.03);
            }
            for (const int i : {0, 1}) {
                ASSERT_EQ(held[i]->holds, loaded[i]);
                ASSERT_EQ(held[i]->asked, loaded[i] ? 0 : 1);
            }
        }
    }
}

TEST_F(Stonefish, WhatDoesNotLetGoIsNotAnsweredWithSuccess) {
    Glue& ball = glue(glue_of("dropper_ball", 0));
    ball.stuck = true;
    start<SimDropper>();
    const Answer refused = ask<SetDropper>("set_dropper", dropper(0));
    EXPECT_FALSE(refused.success);
    EXPECT_NE(refused.message.find("no such joint"), std::string::npos) << refused.message;
    ball.stuck = false;
    EXPECT_TRUE(ask<SetDropper>("set_dropper", dropper(0)).success);
    EXPECT_FALSE(ball.holds);
    EXPECT_FALSE(ask<SetDropper>("set_dropper", dropper(1)).success) << "nobody offers this one's glue";

    start<SimTorpedoLauncher>();
    EXPECT_FALSE(ask<LaunchTorpedo>("launch_torpedo", torpedo(0)).success) << "nobody offers this one's glue";
    glue(glue_of("torpedo", 0)).stuck = true;
    const auto pushes = hear<Float64>("sim/torpedo_0/force");
    run(0.05);
    const Answer stuck = ask<LaunchTorpedo>("launch_torpedo", torpedo(0));
    EXPECT_FALSE(stuck.success);
    EXPECT_NE(stuck.message.find("no such joint"), std::string::npos) << stuck.message;
    EXPECT_TRUE(pushes->empty()) << "it is pushed though it is held";
}

// Killed while everything starts; then as it is told, but that a release takes the ESCs' three seconds, which a kill
// meanwhile ends and another release begins again.
TEST_F(Stonefish, TheKillSwitchReleasesOnlyAfterTheEscsHaveStarted) {
    const rclcpp::QoS latched = rclcpp::QoS(1).transient_local();
    std::mt19937 random(3);
    std::exponential_distribution<double> pause(1.0 / 1.5);
    start<SimKillSwitch>();
    bool killed = true;        // as whoever was there from the start has it
    double released_at = 6.0;  // [s] since the start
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
    const auto late = hear<Bool>("kill_switch", latched);  // who joins later is told how it is
    await([&] { return !late->empty(); }, "the latched state");
    EXPECT_EQ(late->back().data, killed);
}

// As sub_low: each command goes on once, within limits and by what each thruster is still worth, and when they stop
// coming or come late the thrusters stop.
TEST_F(Stonefish, ThrustersPushAsTheyAreToldUntilNobodyTellsThem) {
    std::vector<double> worth(8, 1.0);
    start<SimThrusters>({{"effectiveness", worth}});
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
            EXPECT_TRUE(component->set_parameter({"effectiveness", worth}).successful);
        }
    }
    for (const std::vector<double>& wrong : {std::vector<double>(7, 1.0), std::vector<double>(8, 1.1)}) {
        EXPECT_FALSE(component->set_parameter({"effectiveness", wrong}).successful);
        refuse<SimThrusters>({{"effectiveness", wrong}});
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

TEST_F(Stonefish, TheJawsHoldWhatIsBetweenThem) {
    const Eigen::Vector3d grasp(0.07, 0.35, 0.24);  // base_link_ned
    Glue& pill = glue("sim/grasp/pill/glue");
    Glue& plug = glue("sim/grasp/plug/glue");
    pill.holds = plug.holds = false;
    start<SimGrabber>({{"grasp_point", std::vector<double>(grasp.begin(), grasp.end())},
                       {"objects", std::vector<std::string>{"pill", "plug", ""}}});
    const auto jaws = hear<sensor_msgs::msg::JointState>("sim/joint_setpoints");
    const auto open = SetGrabber::Request().set__open(true);
    const auto close = SetGrabber::Request().set__open(false);
    EXPECT_NE(ask<SetGrabber>("set_grabber", close).message.find("nothing to grab"), std::string::npos);

    const Eigen::Vector3d place(3.0, -2.0, 1.2);
    const Eigen::Quaterniond attitude(Eigen::AngleAxisd(1.1, Eigen::Vector3d(0.2, -0.3, 0.9).normalized()));
    const auto put = [&](const std::string& topic, const Eigen::Vector3d& where) {
        nav_msgs::msg::Odometry msg;
        msg.pose.pose.position.x = where.x();
        msg.pose.pose.position.y = where.y();
        msg.pose.pose.position.z = where.z();
        msg.pose.pose.orientation = message(attitude);
        say(topic, msg);
    };
    put("sim/odometry", place);
    put("/sim/objects/plug/odometry", place + attitude * (grasp + Eigen::Vector3d(0.0, 0.0, 0.2)));
    put("/sim/objects/pill/odometry", place + attitude * (grasp + Eigen::Vector3d(0.0, 0.1, 0.0)));
    const Answer missed = ask<SetGrabber>("set_grabber", close);
    EXPECT_TRUE(missed.success);
    EXPECT_NEAR(missed.after, 1.3, 0.05);  // once the jaws have closed
    EXPECT_NE(missed.message.find("closed on nothing: pill is 0.10 m"), std::string::npos) << missed.message;
    EXPECT_NEAR(jaws->back().position.at(0), 0.8, 1e-9);
    EXPECT_NEAR(jaws->back().position.at(1), -0.8, 1e-9);

    put("/sim/objects/pill/odometry", place + attitude * (grasp + Eigen::Vector3d(0.02, 0.0, 0.03)));
    EXPECT_EQ(ask<SetGrabber>("set_grabber", close).message, "grabber closed on pill");
    EXPECT_TRUE(pill.holds);
    EXPECT_FALSE(plug.holds);
    EXPECT_EQ(ask<SetGrabber>("set_grabber", close).message, "grabber closed, still holding pill");
    EXPECT_EQ(ask<SetGrabber>("set_grabber", open).message, "grabber opened, let go of pill");
    EXPECT_FALSE(pill.holds);
    EXPECT_NEAR(jaws->back().position.at(0), 0.0, 1e-9);
}
