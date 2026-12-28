#include "fixture.hpp"

#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <format>
#include <thread>

#include "sub_mission/checkpoint.hpp"
#include "sub_mission/mission_node.hpp"
#include "sub_mission/watchdog.hpp"

using namespace std::chrono_literals;
using rclcpp::Parameter;
using sub_mission::MissionNode;

namespace {

const char* const LONG = R"(<Wait msec="600000"/>)";
const char* const SHORT = R"(<Wait msec="500"/>)";

bool is_taken(const std::uint16_t port) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    const int probe = socket(AF_INET, SOCK_STREAM, 0);
    const bool taken = bind(probe, reinterpret_cast<const sockaddr*>(&address), sizeof address) != 0;
    close(probe);
    return taken;
}

class Restart : public MissionTest {
   protected:
    Scenario mission(const char* tree) {
        Scenario scenario = scenario_of("map=0 drift=0 unseen=ALL");
        scenario.mission = tree;
        return scenario;
    }
    bool runs() {
        return until([this] { return status.state == MissionStatus::RUNNING; }, 1.0);
    }
    bool runs_nothing() {
        pass(3.0);
        return status.state != MissionStatus::RUNNING && commands.empty();
    }
    void die() {
        crash();
        replace();
    }
};

}

TEST_F(Restart, EachReleaseStartsAMissionWithTheParametersOfThatMoment) {
    start(mission(LONG));
    ASSERT_TRUE(set({Parameter("start_heading", 1.5)}).successful);
    release();
    ASSERT_TRUE(runs());
    EXPECT_EQ(status.role, "SURVEY");
    EXPECT_FLOAT_EQ(status.start_heading, 1.5);

    ASSERT_TRUE(set({Parameter("role", "SEARCH"), Parameter("run_time", 500.0)}).successful);
    pass(2.0);
    EXPECT_EQ(status.role, "SURVEY") << "that is for the next one";
    reset_pose();
    pass(2.0);
    EXPECT_FALSE(ended());
    EXPECT_GT(status.elapsed, 3.0);

    reset_pose(true);
    EXPECT_TRUE(until([this] { return ended(); }, 1.0)) << "the one before";
    kill();
    pass(1.0);
    release();
    ASSERT_TRUE(runs());
    EXPECT_EQ(status.role, "SEARCH");
    EXPECT_NEAR(status.elapsed + status.time_left, 500.0, 0.1);
    EXPECT_LT(status.elapsed, 1.0);
}

TEST_F(Restart, AMissionThatIsOverIsNotBegunAgainBeforeTheNextRelease) {
    start(mission(SHORT));
    release();
    ASSERT_TRUE(until([this] { return ended(); }, 2.0));
    EXPECT_EQ(status.state, MissionStatus::SUCCEEDED);
    commands.clear();
    say_again();
    EXPECT_TRUE(runs_nothing());
    kill();
    release();
    EXPECT_TRUE(until([this] { return ended(); }, 2.0));
    EXPECT_EQ(status.state, MissionStatus::SUCCEEDED);
}

TEST_F(Restart, TheStatusSaysWhatTheNextReleaseRuns) {
    start(mission(SHORT));
    ASSERT_TRUE(set({Parameter("mission", "gate")}).successful);
    EXPECT_EQ(waiting_status.mission, "gate") << "at once";
    EXPECT_EQ(waiting_status.role, "SURVEY");
    ASSERT_TRUE(set({Parameter("role", "SEARCH"), Parameter("mission", "bins"), Parameter("start_heading", 1.5),
                     Parameter("run_time", 700.0)})
                    .successful);
    EXPECT_EQ(waiting_status.mission, "bins");
    EXPECT_EQ(waiting_status.role, "SEARCH");
    EXPECT_FLOAT_EQ(waiting_status.start_heading, 1.5);
    EXPECT_FLOAT_EQ(waiting_status.time_left, 700.0);
    release();
    ASSERT_TRUE(runs());
    waiting_status = MissionStatus();
    ASSERT_TRUE(set({Parameter("mission", "gate")}).successful);
    pass(2.0);
    EXPECT_EQ(status.mission, "bins");
    EXPECT_TRUE(waiting_status.mission.empty());
    kill();
    EXPECT_EQ(status.state, MissionStatus::STOPPED) << "first how it ended";
    EXPECT_EQ(status.mission, "bins");
    EXPECT_TRUE(until([this] { return waiting_status.mission == "gate"; }, 1.1));
}

TEST_F(Restart, WhatNoMissionCanRunWithIsRefusedAndNamed) {
    start(mission(LONG));
    const auto refuses = [this](const std::string& name, const auto& value) {
        const auto result = set({Parameter(name, value)});
        return !result.successful && result.reason.find(name) != std::string::npos;
    };
    EXPECT_TRUE(refuses("role", "PILOT"));
    EXPECT_TRUE(refuses("left_role", "LEFT"));
    EXPECT_TRUE(refuses("mission", "no_such_mission")) << "it was tried";
    EXPECT_TRUE(refuses("run_time", -5.0));
    EXPECT_TRUE(refuses("start_heading", 180.0)) << "degrees that somebody took for radians";
    EXPECT_TRUE(refuses("floor", -0.3));
    EXPECT_TRUE(refuses("ceiling", 0.5));
    EXPECT_TRUE(refuses("groot_port", 65535));
    EXPECT_TRUE(refuses("sizes", std::vector<std::string>{"gate_lane wide"}));
    EXPECT_TRUE(refuses("sizes", std::vector<std::string>{"octagon_radius 1.4"})) << "the others are missing";
    for (const char* wrong :
         {"gate", "gate 1.0", "gate left 0.1", "gate 1.0 -0.1", "gate 1.0 0.1 high", "gate 1.0 0.1 0.2 0.3"}) {
        EXPECT_TRUE(refuses("obstacles", std::vector<std::string>{wrong})) << wrong;
    }
    EXPECT_TRUE(set({Parameter("obstacles", std::vector<std::string>{})}).successful) << "a season without any";
    release();
    ASSERT_TRUE(runs()) << "the last good ones";
    EXPECT_EQ(status.role, "SURVEY");
}

TEST_F(Restart, WithoutAMissionAReleaseDoesNothing) {
    start(mission(""));
    ASSERT_EQ(waiting_status.warnings.size(), 1u);
    EXPECT_NE(waiting_status.warnings[0].find("a release does nothing"), std::string::npos);
    EXPECT_TRUE(waiting_status.mission.empty());
    release();
    EXPECT_TRUE(runs_nothing());
    ASSERT_TRUE(set({Parameter("mission", "gate")}).successful);
    EXPECT_TRUE(runs_nothing());
    die();
    EXPECT_TRUE(runs_nothing()) << "also if another process hears of that release";
    kill();
    release();
    EXPECT_TRUE(runs());
}

TEST_F(Restart, GrootSeesEveryRun) {
    constexpr std::uint16_t PORT = 28411;
    start(mission(LONG));
    ASSERT_TRUE(set({Parameter("groot_port", PORT)}).successful);
    for (int run = 0; run < 3; ++run) {
        ASSERT_FALSE(run == 0 && is_taken(PORT));
        release();
        ASSERT_TRUE(runs());
        EXPECT_TRUE(is_taken(PORT)) << run;
        kill();
    }
}

TEST_F(Restart, AMissionThatDiesInItsRunIsTakenUpThreeTimes) {
    start(mission(LONG));
    ASSERT_TRUE(set({Parameter("role", "SEARCH")}).successful);
    release();
    ASSERT_TRUE(runs());
    ASSERT_TRUE(set({Parameter("role", "SURVEY")}).successful);
    for (int death = 1; death <= MissionNode::MAX_TAKEOVERS; ++death) {
        SCOPED_TRACE(death);
        pass(1.0);
        die();
        pass(3.0);
        EXPECT_EQ(status.state, MissionStatus::RUNNING);
        EXPECT_EQ(status.role, "SEARCH") << "with what it was released with";
        EXPECT_GT(status.elapsed, death * 3.0);
    }
    die();
    commands.clear();
    status = MissionStatus();
    EXPECT_TRUE(runs_nothing()) << "it would only go on dying";
    kill();
    release();
    ASSERT_TRUE(runs());
    EXPECT_EQ(status.role, "SURVEY");
    EXPECT_LT(status.elapsed, 1.0);
}

TEST_F(Restart, ARunThatIsOverIsNotTakenUp) {
    start(mission(SHORT));
    release();
    ASSERT_TRUE(until([this] { return ended(); }, 2.0));
    die();
    commands.clear();
    EXPECT_TRUE(runs_nothing()) << "by itself";

    start(mission(LONG));
    release();
    ASSERT_TRUE(runs());
    crash();
    kill();
    status = MissionStatus();
    replace();
    EXPECT_TRUE(runs_nothing()) << "or by a kill that only the next process hears of";
}

TEST_F(Restart, WhatWasSetSurvivesTheProcessAndNotTheLaunch) {
    start(mission(LONG));
    ASSERT_TRUE(
        set({Parameter("role", "SEARCH"), Parameter("run_time", 720.0), Parameter("left_role", "SURVEY")}).successful);
    die();
    EXPECT_EQ(parameter("role").as_string(), "SEARCH") << "as ros2 param get reads it back";
    release();
    ASSERT_TRUE(runs());
    EXPECT_EQ(status.role, "SEARCH");
    EXPECT_NEAR(status.elapsed + status.time_left, 720.0, 0.1);
    reset_pose();
    pass(1.0);
    die();
    pass(3.0);
    EXPECT_EQ(status.state, MissionStatus::RUNNING);
    EXPECT_GT(status.elapsed, 3.0);

    interrupt();
    replace();
    EXPECT_EQ(parameter("role").as_string(), "SURVEY");
    EXPECT_EQ(parameter("run_time").as_double(), course->scenario.run_time);
}

TEST(Process, EndsWhenItHangsAndNotWhenItIsSlow) {
    const auto survives = [](const std::chrono::milliseconds every) {
        const pid_t process = fork();
        if (process == 0) {
            sub_mission::Watchdog watchdog(500ms);
            for (int i = 0; i < 5; ++i) {
                std::this_thread::sleep_for(every);
                watchdog.feed();
            }
            _exit(0);
        }
        int status = 0;
        waitpid(process, &status, 0);
        return WIFEXITED(status);
    };
    EXPECT_TRUE(survives(300ms));
    EXPECT_FALSE(survives(2s));
}

TEST(Process, LeavesACheckpointOnlyIfItDies) {
    const std::filesystem::path directory =
        std::filesystem::path(::testing::TempDir()) / std::format("sub_mission_process_{}", getpid());
    std::filesystem::create_directories(directory);
    // As a process that died in a run leaves it, named by the pid of its parent.
    const std::filesystem::path file = directory / std::format("sub_mission_{}_.json", getpid());
    sub_mission::Checkpoint left;
    left.next.mission = "gate";
    for (const auto& [name, size] : MissionTest::sizes()) {
        left.next.sizes.push_back(std::format("{} {}", name, size));
    }
    left.run.emplace();
    left.run->parameters = left.next;
    left.save(file);

    int taken_over = 0;
    for (const int signal : {SIGKILL, SIGKILL, SIGINT, SIGTERM}) {
        SCOPED_TRACE(signal);
        if (!std::filesystem::exists(file)) {
            left.save(file);
            taken_over = 0;
        }
        const pid_t process = fork();
        if (process == 0) {
            setenv("TMPDIR", directory.c_str(), 1);
            execl(MISSION_EXECUTABLE, "mission", nullptr);
            _exit(127);
        }
        ++taken_over;
        const auto deadline = std::chrono::steady_clock::now() + 20s;
        const auto crashes = [&] { return sub_mission::Checkpoint::load(file)->run->crashes; };
        while (crashes() < taken_over && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(10ms);
        }
        EXPECT_EQ(crashes(), taken_over);
        ::kill(process, signal);
        int status = 0;
        waitpid(process, &status, 0);
        EXPECT_EQ(std::filesystem::exists(file), signal == SIGKILL);
        EXPECT_TRUE(signal == SIGKILL || (WIFEXITED(status) && WEXITSTATUS(status) == 0));
    }
    std::filesystem::remove_all(directory);
}
