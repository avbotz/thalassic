// What the crew and the mission's process see of the supervisor: a real child process for each run, which here is a
// shell script that notes down how it was started and does as it is told.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sub_mission/checkpoint.hpp"
#include "sub_mission/supervisor.hpp"

using namespace std::chrono_literals;
using sub_control_interfaces::msg::PoseReset;
using sub_mission_interfaces::msg::MissionStatus;

namespace {

constexpr auto A_WHILE = 250ms;  // in which it would have done what it must not

class RosEnvironment : public ::testing::Environment {
   public:
    void SetUp() override {
        // As launch starts it.
        const std::array arguments = {"restart", "--ros-args", "-p", "mission:=gate"};
        rclcpp::init(static_cast<int>(arguments.size()), arguments.data());
    }
    void TearDown() override { rclcpp::shutdown(); }
};

const auto *const ros_environment = ::testing::AddGlobalTestEnvironment(new RosEnvironment);

class Restart : public ::testing::Test {
   protected:
    void SetUp() override {
        std::filesystem::create_directories(directory);
        std::ofstream(directory / "mission") << R"sh(#!/bin/bash
cd "$(dirname "$0")"
if [[ "$*" == *check:=true* ]]; then
  [[ "$*" != *mission:=broken* && ! -e broken ]]
  exit
fi
echo $$ > pid
echo "$*" >> starts
trap 'echo stopped >> stops; exit 0' INT TERM
[ -e after_start ] && . ./after_start
while :; do sleep 0.02; done
)sh";
        chmod((directory / "mission").c_str(), 0755);
        kill_switch = world->create_publisher<std_msgs::msg::Bool>("kill_switch", rclcpp::QoS(1).transient_local());
        pose_reset = world->create_publisher<PoseReset>("control/pose_reset", rclcpp::QoS(1).transient_local());
        reports = world->create_publisher<MissionStatus>("mission/status", rclcpp::QoS(1).transient_local());
        status = world->create_subscription<MissionStatus>("mission/status", rclcpp::QoS(10).transient_local(),
                                                           [this](const MissionStatus &msg) { told = msg; });
        start();
    }

    void TearDown() override {
        if (supervisor) {
            supervisor->stop();
        }
        std::filesystem::remove_all(directory);
    }

    void start() { supervisor = std::make_shared<Supervisor>((directory / "mission").string(), directory); }

    // Another takes the place of one that died.
    void respawn() {
        supervisor->stop();
        supervisor.reset();
        start();
    }

    // Runs the supervisor until `done`, or for as long as `limit`.
    bool until(const std::function<bool()> &done, const std::chrono::milliseconds limit = 10s) {
        const auto deadline = std::chrono::steady_clock::now() + limit;
        while (!done() && std::chrono::steady_clock::now() < deadline) {
            rclcpp::spin_some(supervisor);
            rclcpp::spin_some(world);
            supervisor->step();
            std::this_thread::sleep_for(5ms);
        }
        return done();
    }

    void kill(const bool killed) {
        std_msgs::msg::Bool msg;
        msg.data = killed;
        kill_switch->publish(msg);
    }

    void release(const int stamp, const bool new_run = true) {
        kill(false);
        PoseReset msg;
        msg.header.stamp.sec = stamp;
        msg.new_run = new_run;
        pose_reset->publish(msg);
    }

    std::vector<std::string> lines(const char *file) const {
        std::ifstream text(directory / file);
        std::vector<std::string> lines;
        for (std::string line; std::getline(text, line);) {
            lines.push_back(line);
        }
        return lines;
    }

    void write(const char *file, const std::string &text = "") const { std::ofstream(directory / file) << text; }

    // Whether as many missions have been started so far, and no more.
    bool started(const std::size_t times) {
        const auto starts = [&] { return lines("starts").size(); };
        return until([&] { return starts() >= times; }) && !until([&] { return starts() > times; }, A_WHILE);
    }

    // Whether the last one was started with that argument.
    bool started_with(const std::string &argument) const {
        return lines("starts").back().find(argument) != std::string::npos;
    }

    // The script has no way to do so itself: keeps the checkpoint of the run that was released at `stamp`.
    void save(const int stamp, const bool over = false, const std::string &role = "SURVEY") const {
        const std::string start = lines("starts").back();
        const std::size_t at = start.find("checkpoint:=") + 12;
        Checkpoint progress;
        progress.run = static_cast<std::int64_t>(stamp) * 1'000'000'000;
        progress.over = over;
        progress.arguments = {"-p", "role:=" + role};
        progress.save(start.substr(at, start.find(' ', at) - at));
    }

    pid_t mission() const { return std::stoi(lines("pid").at(0)); }

    template <typename Value>
    rcl_interfaces::msg::SetParametersResult set(const std::string &name, const Value &value) {
        return supervisor->set_parameter(rclcpp::Parameter(name, value));
    }

    const std::filesystem::path directory =
        std::filesystem::path(::testing::TempDir()) /
        std::format("restart_{}_{}", ::getpid(), ::testing::UnitTest::GetInstance()->current_test_info()->name());
    rclcpp::Node::SharedPtr world = rclcpp::Node::make_shared("world");
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr kill_switch;
    rclcpp::Publisher<PoseReset>::SharedPtr pose_reset;
    rclcpp::Publisher<MissionStatus>::SharedPtr reports;  // the mission's own word
    rclcpp::Subscription<MissionStatus>::SharedPtr status;
    std::optional<MissionStatus> told;
    std::shared_ptr<Supervisor> supervisor;
};

TEST_F(Restart, EachReleaseStartsAMissionWithTheParametersOfThatMoment) {
    ASSERT_TRUE(set("start_heading", 1.5).successful);
    release(100);
    ASSERT_TRUE(started(1));
    for (const char *argument : {"mission:=gate", "role:=SURVEY", "start_heading:=1.5", "resume:=false",
                                 "capabilities:=[torpedoes, droppers]", "__node:=sub_mission"}) {
        EXPECT_TRUE(started_with(argument)) << argument;
    }
    ASSERT_TRUE(set("role", "SEARCH").successful);
    release(150, false);  // a pose reset during the run is no release
    EXPECT_TRUE(started(1));
    EXPECT_TRUE(lines("stops").empty());

    release(200);
    ASSERT_TRUE(started(2));
    EXPECT_EQ(lines("stops").size(), 1u) << "the one before";
    EXPECT_TRUE(started_with("role:=SEARCH") && started_with("resume:=false"));

    kill(true);
    ASSERT_TRUE(until([&] { return lines("stops").size() == 2; })) << "also if it still waits to begin";
    kill(false);  // which begins another run, once sub_control says so
    EXPECT_TRUE(started(2));
    release(300);
    EXPECT_TRUE(started(3));
}

TEST_F(Restart, TheStatusSaysWhatTheNextReleaseRuns) {
    const auto says = [this](const std::string &mission, const std::string &role) {
        return until([&] {
            return told && told->state == MissionStatus::WAITING && told->mission == mission && told->role == role;
        });
    };
    EXPECT_TRUE(says("gate", "SURVEY"));
    ASSERT_TRUE(
        supervisor
            ->set_parameters_atomically({rclcpp::Parameter("role", "SEARCH"), rclcpp::Parameter("mission", "bins"),
                                         rclcpp::Parameter("start_heading", 1.5)})
            .successful);
    EXPECT_TRUE(says("bins", "SEARCH"));
    EXPECT_FLOAT_EQ(told->start_heading, 1.5);
    // While one runs it is that one's to tell; after it, the next one's turn.
    write("after_start", "while [ ! -e done ]; do sleep 0.02; done; exit 0\n");
    told.reset();
    release(100);
    ASSERT_TRUE(started(1));
    EXPECT_FALSE(told);
    write("done");
    EXPECT_TRUE(says("bins", "SEARCH"));
}

TEST_F(Restart, WhatNoMissionCanRunWithIsRefusedAndNamed) {
    const auto refuses = [this](const std::string &name, const auto &value) {
        const auto result = set(name, value);
        return !result.successful && result.reason.find(name) != std::string::npos;
    };
    EXPECT_TRUE(refuses("role", "PILOT"));
    EXPECT_TRUE(refuses("left_role", "LEFT"));
    EXPECT_TRUE(refuses("mission", "broken")) << "it was tried";
    EXPECT_TRUE(refuses("run_time", -5.0));
    EXPECT_TRUE(refuses("start_delay", NAN));
    EXPECT_TRUE(refuses("start_heading", 180.0)) << "degrees that somebody took for radians";
    EXPECT_TRUE(refuses("floor", -0.3));
    EXPECT_TRUE(refuses("ceiling", 0.5));
    EXPECT_TRUE(refuses("groot_port", 65535));
    EXPECT_TRUE(refuses("sizes", std::vector<std::string>{"gate_lane wide"}));
    EXPECT_TRUE(refuses("sizes", std::vector<std::string>{"octagon_radius 1.4"})) << "the others are missing";
    for (const char *wrong :
         {"gate", "gate 1.0", "gate left 0.1", "gate 1.0 -0.1", "gate 1.0 0.1 high", "gate 1.0 0.1 0.2 0.3"}) {
        EXPECT_TRUE(refuses("obstacles", std::vector<std::string>{wrong})) << wrong;
    }
    EXPECT_TRUE(set("obstacles", std::vector<std::string>{}).successful) << "a season without any";
    release(100);
    ASSERT_TRUE(started(1));
    EXPECT_TRUE(started_with("role:=SURVEY") && started_with("mission:=gate")) << "the last good ones";

    supervisor->stop();
    supervisor.reset();
    write("broken");
    EXPECT_THROW(start(), std::invalid_argument) << "in the water would be too late to find out";
}

TEST_F(Restart, WithoutAMissionAReleaseDoesNothing) {
    ASSERT_TRUE(set("mission", "").successful);
    ASSERT_TRUE(until([&] { return told && told->mission.empty() && told->warnings.size() == 1; }));
    EXPECT_NE(told->warnings[0].find("a release does nothing"), std::string::npos);
    release(100);
    EXPECT_FALSE(until([&] { return !lines("starts").empty(); }, A_WHILE));
    ASSERT_TRUE(set("mission", "gate").successful);  // which is for the next one
    EXPECT_FALSE(until([&] { return !lines("starts").empty(); }, A_WHILE));
    release(200);
    EXPECT_TRUE(started(1));
}

// --- What a run survives

TEST_F(Restart, AMissionThatDiesInItsRunIsReplacedThreeTimes) {
    ASSERT_TRUE(set("role", "SEARCH").successful);
    release(100);
    ASSERT_TRUE(started(1));
    save(100, false, "SEARCH");
    ASSERT_TRUE(set("role", "SURVEY").successful);  // for the next run
    ::kill(mission(), SIGKILL);
    ASSERT_TRUE(started(2));
    EXPECT_TRUE(started_with("resume:=true") && started_with("role:=SEARCH")) << "with what it was released with";
    write("after_start", "kill -9 $$\n");  // dead at once every time from now on
    ::kill(mission(), SIGKILL);
    EXPECT_TRUE(started(1 + Supervisor::MAX_RELAUNCHES));
    std::filesystem::remove(directory / "after_start");
    release(200);
    ASSERT_TRUE(started(2 + Supervisor::MAX_RELAUNCHES));
    EXPECT_TRUE(started_with("resume:=false") && started_with("role:=SURVEY"));
    // Not once it is over, though it falls on its way out, nor if it ends by itself.
    save(200, true);
    ::kill(mission(), SIGKILL);
    EXPECT_TRUE(started(2 + Supervisor::MAX_RELAUNCHES));
    for (const char *ending : {"exit 1\n", "exit 0\n"}) {
        write("after_start", ending);
        const std::size_t before = lines("starts").size();
        release(300 + static_cast<int>(before));
        EXPECT_TRUE(started(before + 1)) << ending;
    }
}

TEST_F(Restart, AMissionThatHangsIsReplacedAndASlowOneIsNot) {
    supervisor->hangs_after = 600ms;
    const auto replaced = [this, before = std::size_t{1}] { return lines("starts").size() > before; };
    const auto replaced_while = [&](const std::function<void()> &sign_of_life) {
        for (int i = 0; i < 9 && !replaced(); ++i) {
            sign_of_life();
            until(replaced, 100ms);
        }
        return replaced();
    };
    const auto waits_for = [this](const std::string &what) {
        MissionStatus status;
        status.warnings = {"waiting for " + what};
        reports->publish(status);
    };
    release(100);
    ASSERT_TRUE(started(1));
    const pid_t hung = mission();
    EXPECT_FALSE(until(replaced, 1s)) << "it is still starting";
    EXPECT_FALSE(replaced_while([&] { waits_for("sub_control to arm (control/status)"); }));
    EXPECT_FALSE(replaced_while([&] { save(100); })) << "its reports may not get through";
    EXPECT_TRUE(until(replaced, 3s)) << "it has fallen silent";
    EXPECT_NE(::kill(hung, 0), 0);

    release(200);
    ASSERT_TRUE(started(3));
    waits_for("sub_control to arm (control/status)");
    EXPECT_TRUE(until([&] {
        waits_for(std::string(RELEASE));
        return lines("starts").size() > 3;
    })) << "it has not heard of its own release";
}

TEST_F(Restart, ASupervisorThatDiesLeavesTheRunAndWhatWasSetToTheNextOne) {
    ASSERT_TRUE(
        supervisor
            ->set_parameters_atomically({rclcpp::Parameter("role", "SEARCH"), rclcpp::Parameter("run_time", 720.0),
                                         rclcpp::Parameter("left_role", "SURVEY")})
            .successful);
    respawn();
    EXPECT_EQ(supervisor->get_parameter("role").as_string(), "SEARCH") << "as ros2 param get reads it back";
    release(100);
    ASSERT_TRUE(started(1));
    EXPECT_TRUE(started_with("role:=SEARCH") && started_with("run_time:=720") && started_with("left_role:=SURVEY"));
    save(100, false, "SEARCH");
    ASSERT_TRUE(set("role", "SURVEY").successful);
    release(150, false);  // the last reset it hears of may be one during the run
    respawn();
    ASSERT_TRUE(started(2));
    EXPECT_TRUE(started_with("resume:=true") && started_with("role:=SEARCH"));
    for (const bool finished : {true, false}) {  // or killed meanwhile
        save(100, finished);
        kill(!finished);
        respawn();
        EXPECT_TRUE(started(2)) << "the run is over";
    }
    // A mission that is chosen after a release that had none to run is for the one after that.
    ASSERT_TRUE(set("mission", "").successful);
    release(200);
    EXPECT_TRUE(started(2));
    ASSERT_TRUE(set("mission", "gate").successful);
    respawn();
    EXPECT_TRUE(started(2));
    // The end of the launch ends it all.
    supervisor->stop();
    supervisor->forget();
    supervisor.reset();
    start();
    EXPECT_EQ(supervisor->get_parameter("role").as_string(), "SURVEY");
    EXPECT_EQ(supervisor->get_parameter("run_time").as_double(), MissionParameters().run_time);
}

}  // namespace
