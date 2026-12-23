// The supervisor with a shell script for a mission, which notes down how it was started and does as it is told.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sub_mission/checkpoint.hpp"
#include "sub_mission/supervisor.hpp"

using namespace std::chrono_literals;

namespace {

using StatusMsg = sub_mission_interfaces::msg::MissionStatus;

class RosEnvironment : public ::testing::Environment {
   public:
    void SetUp() override { rclcpp::init(0, nullptr); }
    void TearDown() override { rclcpp::shutdown(); }
};

const auto *const ros_environment = ::testing::AddGlobalTestEnvironment(new RosEnvironment);

class RestartTest : public ::testing::Test {
   protected:
    void SetUp() override {
        directory =
            std::filesystem::path(::testing::TempDir()) /
            std::format("restart_{}_{}", ::getpid(), ::testing::UnitTest::GetInstance()->current_test_info()->name());
        std::filesystem::remove_all(directory);
        std::filesystem::create_directories(directory);
        std::ofstream(directory / "mission") << R"sh(#!/bin/bash
cd "$(dirname "$0")"
if [[ "$*" == *check:=true* ]]; then
  echo "$*" >> checks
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
        world = rclcpp::Node::make_shared("world");
        kill_switch = world->create_publisher<std_msgs::msg::Bool>("kill_switch", rclcpp::QoS(1).transient_local());
        pose_reset = world->create_publisher<sub_control_interfaces::msg::PoseReset>("control/pose_reset",
                                                                                     rclcpp::QoS(1).transient_local());
        status = world->create_subscription<StatusMsg>("mission/status", rclcpp::QoS(10).transient_local(),
                                                       [this](const StatusMsg &msg) { told.push_back(msg); });
        start();
    }

    void TearDown() override {
        supervisor->stop();
        std::filesystem::remove_all(directory);
    }

    void start() { supervisor = std::make_shared<Supervisor>((directory / "mission").string(), directory); }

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
        sub_control_interfaces::msg::PoseReset msg;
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

    bool started(const std::size_t times) {
        return until([&] { return lines("starts").size() >= times; });
    }

    // The file the mission is told to keep.
    std::string checkpoint() const {
        const std::string start = lines("starts").back();
        const std::size_t at = start.find("checkpoint:=") + 12;
        return start.substr(at, start.find(' ', at) - at);
    }

    void save(const int stamp, const bool over = false, const std::string &role = "SURVEY") const {
        Checkpoint progress;
        progress.run = static_cast<std::int64_t>(stamp) * 1'000'000'000;
        progress.over = over;
        progress.arguments = {"-p", "role:=" + role};
        progress.save(checkpoint());
    }

    void setRole(const std::string &role) { supervisor->set_parameter(rclcpp::Parameter("role", role)); }

    std::filesystem::path directory;
    std::shared_ptr<rclcpp::Node> world;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr kill_switch;
    rclcpp::Publisher<sub_control_interfaces::msg::PoseReset>::SharedPtr pose_reset;
    rclcpp::Subscription<StatusMsg>::SharedPtr status;
    std::vector<StatusMsg> told;
    std::shared_ptr<Supervisor> supervisor;
};

bool has(const std::string &text, const std::string &part) { return text.find(part) != std::string::npos; }

TEST_F(RestartTest, EachRunTakesTheParametersOfItsRelease) {
    ASSERT_TRUE(supervisor->set_parameter(rclcpp::Parameter("start_heading", 1.5)).successful);
    release(100);
    ASSERT_TRUE(started(1));
    EXPECT_TRUE(has(lines("starts")[0], "role:=SURVEY"));
    EXPECT_TRUE(has(lines("starts")[0], "start_heading:=1.5"));
    EXPECT_TRUE(has(lines("starts")[0], "capabilities:=[torpedoes, droppers]"));
    EXPECT_TRUE(has(lines("starts")[0], "resume:=false"));
    EXPECT_TRUE(has(lines("starts")[0], "__node:=sub_mission"));
    setRole("SEARCH");
    EXPECT_FALSE(until([&] { return lines("starts").size() > 1; }, 300ms)) << "not in the middle of a run";
    release(200);
    ASSERT_TRUE(started(2));
    EXPECT_EQ(lines("stops").size(), 1u);
    EXPECT_TRUE(has(lines("starts")[1], "role:=SEARCH"));
    EXPECT_TRUE(has(lines("starts")[1], "resume:=false"));
}

TEST_F(RestartTest, TheStatusSaysWhatTheNextReleaseRuns) {
    ASSERT_TRUE(until([&] { return told.size() == 1; }));
    EXPECT_EQ(told[0].state, StatusMsg::WAITING);
    EXPECT_EQ(told[0].role, "SURVEY");
    EXPECT_TRUE(std::isnan(told[0].start_heading));
    ASSERT_TRUE(
        supervisor
            ->set_parameters_atomically({rclcpp::Parameter("role", "SEARCH"), rclcpp::Parameter("mission", "gate"),
                                         rclcpp::Parameter("start_heading", 1.5)})
            .successful);
    setRole("PILOT");  // refused, and no news
    ASSERT_TRUE(until([&] { return told.size() == 2; }));
    EXPECT_EQ(told[1].role, "SEARCH");
    EXPECT_EQ(told[1].mission, "gate");
    EXPECT_FLOAT_EQ(told[1].start_heading, 1.5);
    // While one runs it is that one's to tell; after it, the next one's turn.
    std::ofstream(directory / "after_start") << "while [ ! -e done ]; do sleep 0.02; done; exit 0\n";
    release(100);
    ASSERT_TRUE(started(1));
    EXPECT_FALSE(until([&] { return told.size() > 2; }, 300ms));
    std::ofstream(directory / "done") << "";
    ASSERT_TRUE(until([&] { return told.size() == 3; }));
    EXPECT_EQ(told[2].state, StatusMsg::WAITING);
    EXPECT_EQ(told[2].role, "SEARCH");
}

TEST_F(RestartTest, OnlyANewRunStartsAMission) {
    release(100);
    ASSERT_TRUE(started(1));
    release(150, false);  // a pose reset during the run
    EXPECT_FALSE(until([&] { return lines("starts").size() > 1 || !lines("stops").empty(); }, 500ms));
}

TEST_F(RestartTest, BadParametersAreRefusedAndTheLastGoodOnesKept) {
    const auto set = [&](const rclcpp::Parameter &parameter) { return supervisor->set_parameter(parameter); };
    const auto refused = set(rclcpp::Parameter("role", "PILOT"));
    EXPECT_FALSE(refused.successful);
    EXPECT_TRUE(has(refused.reason, "SURVEY or SEARCH")) << refused.reason;
    EXPECT_FALSE(set(rclcpp::Parameter("run_time", -5.0)).successful);
    EXPECT_FALSE(set(rclcpp::Parameter("ceiling", 0.5)).successful);
    EXPECT_FALSE(set(rclcpp::Parameter("mission", "broken")).successful);  // it was tried
    EXPECT_TRUE(set(rclcpp::Parameter("mission", "gate")).successful);
    release(100);
    ASSERT_TRUE(started(1));
    EXPECT_TRUE(has(lines("starts")[0], "role:=SURVEY"));
    EXPECT_TRUE(has(lines("starts")[0], "mission:=gate"));
    EXPECT_TRUE(has(lines("starts")[0], "run_time:=900"));
}

TEST_F(RestartTest, AMissionThatDoesNotLoadIsToldBeforeTheRelease) {
    EXPECT_EQ(lines("checks").size(), 1u);
    supervisor.reset();
    std::ofstream(directory / "broken") << "";
    EXPECT_THROW(start(), std::invalid_argument);
    std::filesystem::remove(directory / "broken");
    start();
}

TEST_F(RestartTest, EditedTreesAreTriedRightAway) {
    const std::string edited = (directory / "edited.xml").string();
    std::ofstream(edited) << "<root/>";
    ASSERT_TRUE(supervisor->set_parameter(rclcpp::Parameter("mission", edited)).successful);
    until([] { return false; }, 100ms);
    const std::size_t before = lines("checks").size();
    std::filesystem::last_write_time(edited, std::filesystem::file_time_type::clock::now() + 5s);
    EXPECT_TRUE(until([&] { return lines("checks").size() > before; }));
    EXPECT_FALSE(until([&] { return lines("checks").size() > before + 1; }, 3s)) << "once is enough";
}

TEST_F(RestartTest, AMissionThatDiesIsReplaced) {
    release(100);
    ASSERT_TRUE(started(1));
    save(100);
    std::ofstream(directory / "after_start") << "kill -9 $$\n";
    // Dead at once every time from now on.
    ASSERT_EQ(::kill(std::stoi(lines("pid").at(0)), SIGKILL), 0);
    ASSERT_TRUE(started(1 + Supervisor::MAX_RELAUNCHES));
    for (int i = 1; i <= Supervisor::MAX_RELAUNCHES; ++i) {
        EXPECT_TRUE(has(lines("starts")[i], "resume:=true"));
    }
    EXPECT_FALSE(until([&] { return lines("starts").size() > 1 + Supervisor::MAX_RELAUNCHES; }, 500ms));
    // Which is what it says now: nothing is going on any more.
    EXPECT_TRUE(until([&] { return told.size() == 2; }));
    // The next run is a clean one.
    std::filesystem::remove(directory / "after_start");
    release(200);
    ASSERT_TRUE(started(2 + Supervisor::MAX_RELAUNCHES));
    EXPECT_TRUE(has(lines("starts").back(), "resume:=false"));
    EXPECT_FALSE(std::filesystem::exists(checkpoint()));
}

TEST_F(RestartTest, OneThatFallsOnItsWayOutIsNotReplaced) {
    release(100);
    ASSERT_TRUE(started(1));
    save(100, true);
    ASSERT_EQ(::kill(std::stoi(lines("pid").at(0)), SIGKILL), 0);
    EXPECT_FALSE(until([&] { return lines("starts").size() > 1; }, 500ms));
}

TEST_F(RestartTest, ARunGoesOnWithTheParametersOfItsRelease) {
    setRole("SEARCH");
    release(100);
    ASSERT_TRUE(started(1));
    save(100, false, "SEARCH");
    setRole("SURVEY");  // for the next one
    ASSERT_EQ(::kill(std::stoi(lines("pid").at(0)), SIGKILL), 0);
    ASSERT_TRUE(started(2));
    EXPECT_TRUE(has(lines("starts")[1], "role:=SEARCH"));
    // The new supervisor only knows what it was launched with.
    supervisor->stop();
    supervisor.reset();
    start();
    ASSERT_TRUE(started(3));
    EXPECT_TRUE(has(lines("starts")[2], "resume:=true"));
    EXPECT_TRUE(has(lines("starts")[2], "role:=SEARCH"));
}

TEST_F(RestartTest, AKillEndsTheMissionAndNothingReplacesIt) {
    release(100);
    ASSERT_TRUE(started(1));
    save(100);
    ASSERT_TRUE(until([&] { return told.size() == 1; }));
    kill(true);
    ASSERT_TRUE(until([&] { return lines("stops").size() == 1; })) << "also if it still waits to begin";
    EXPECT_TRUE(until([&] { return told.size() == 2; }));  // the next release's turn
    EXPECT_FALSE(until([&] { return lines("starts").size() > 1; }, 500ms));
    kill(false);  // which begins another run, once sub_control says so
    EXPECT_FALSE(until([&] { return lines("starts").size() > 1; }, 500ms));
    release(200);
    ASSERT_TRUE(started(2));
    EXPECT_TRUE(has(lines("starts")[1], "resume:=false"));
}

TEST_F(RestartTest, OneThatFailsToStartOrFinishesIsLeft) {
    for (const auto &[ending, stamp] : {std::pair{"exit 1\n", 100}, {"exit 0\n", 200}}) {
        std::ofstream(directory / "after_start") << ending;
        const std::size_t before = lines("starts").size();
        release(stamp);
        ASSERT_TRUE(started(before + 1));
        EXPECT_FALSE(until([&] { return lines("starts").size() > before + 1; }, 500ms)) << ending;
    }
}

TEST_F(RestartTest, ARespawnedSupervisorCarriesOnWithTheRun) {
    release(100);
    ASSERT_TRUE(started(1));
    save(100);
    supervisor->stop();
    supervisor.reset();
    start();
    ASSERT_TRUE(started(2));  // from the latched reset
    EXPECT_TRUE(has(lines("starts")[1], "resume:=true"));
    // Which may be a later one, during the run.
    release(150, false);
    supervisor->stop();
    supervisor.reset();
    start();
    ASSERT_TRUE(started(3));
    EXPECT_TRUE(has(lines("starts")[2], "resume:=true"));
    for (const bool finished : {true, false}) {  // or killed meanwhile
        save(100, finished);
        kill(!finished);
        supervisor->stop();
        supervisor.reset();
        start();
        EXPECT_FALSE(until([&] { return lines("starts").size() > 3; }, 500ms)) << "the run is over";
    }
    release(200);
    ASSERT_TRUE(started(4));
    EXPECT_TRUE(has(lines("starts")[3], "resume:=false"));
}

TEST(MissionParametersTest, AVehicleWithNothingFittedCanBeSaidOnACommandLine) {
    MissionParameters parameters;
    parameters.mission = "gate";
    parameters.capabilities = {};
    std::vector<std::string> arguments = parameters.arguments();
    arguments.insert(arguments.begin(), "--ros-args");
    rclcpp::Node node("bare", rclcpp::NodeOptions().arguments(arguments));
    MissionParameters taken;
    taken.declare(node);
    EXPECT_NO_THROW(taken.validate());
    EXPECT_EQ(std::ranges::count(taken.capabilities, "torpedoes"), 0);
    EXPECT_TRUE(std::isnan(taken.start_heading));
}

TEST(MissionParametersTest, NameWhatIsWrong) {
    MissionParameters parameters;
    EXPECT_NO_THROW(parameters.validate());
    parameters.groot_port = 65535;
    EXPECT_THROW(parameters.validate(), std::invalid_argument);
    parameters = {};
    parameters.floor = -0.3;
    EXPECT_THROW(parameters.validate(), std::invalid_argument);
    parameters = {};
    parameters.start_heading = INFINITY;
    EXPECT_THROW(parameters.validate(), std::invalid_argument);
}

}  // namespace
