#include "fixture.hpp"
#include "sub_mission/mission_node.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <functional>
#include <random>
#include <utility>

struct Interruption {
    const char* name;
    void (*happen)(MissionTest&);
    double least;
    std::size_t times = 99;
};

const Interruption INTERRUPTIONS[] = {
    {"ThePoseIsZeroed", [](MissionTest& run) { run.reset_pose(); }, 9000.0},
    {"SubControlIsGoneForAWhile", [](MissionTest& run) { run.lose_sub_control(1.5); }, 8500.0},
    {"SubControlCutsTheThrusters",
     [](MissionTest& run) {
         run.failsafe = true;
         run.course->hull.let_go();
         run.pass(1.5);
         run.failsafe = false;
     },
     8500.0},
    {"TheNextCommandIsLost", [](MissionTest& run) { run.lost_commands = 1; }, 9000.0},
    {"SubVisionStartsAgain", [](MissionTest& run) { run.restart_vision(); }, 9000.0},
    {"TheMissionProcessDies",
     [](MissionTest& run) {
         run.crash();
         run.pass(3.0);
         run.replace();
     },
     8000.0, sub_mission::MissionNode::MAX_TAKEOVERS},
};

class Interruptions : public MissionTest, public ::testing::WithParamInterface<Interruption> {};

INSTANTIATE_TEST_SUITE_P(All, Interruptions, ::testing::ValuesIn(INTERRUPTIONS), NAME);

constexpr std::array MOMENTS = {15.0, 60.0, 100.0, 125.0, 150.0, 175.0, 205.0};  // [s]

TEST_P(Interruptions, CostNextToNothingWheneverTheyHappen) {
    for (std::size_t next = 0; next < MOMENTS.size();) {
        start(scenario_of("drift=0"));
        release();
        for (std::size_t times = 0; times < GetParam().times && next < MOMENTS.size(); ++times, ++next) {
            ASSERT_TRUE(until([&] { return course->time >= MOMENTS[next]; }, MOMENTS[next]));
            GetParam().happen(*this);
        }
        ASSERT_TRUE(until([this] { return ended(); }, 300.0));
        course->referee.end();
        EXPECT_GE(course->referee.score(), GetParam().least);
        EXPECT_TRUE(course->hull.hits.empty());
        EXPECT_EQ(status.state, MissionStatus::SUCCEEDED);
    }
}

TEST_F(MissionTest, AnyMixOfThemLeavesARunThatScores) {
    std::mt19937 random(7);
    for (int flight = 0; flight < 3; ++flight) {
        SCOPED_TRACE(flight);
        start(scenario_of("drift=0 layout=" + LAYOUTS[2 * flight].name));
        release();
        while (tick() && !ended()) {
            if (std::uniform_real_distribution(0.0, 25.0)(random) < DT) {
                INTERRUPTIONS[random() % std::size(INTERRUPTIONS)].happen(*this);
            }
        }
        course->referee.end();
        EXPECT_EQ(status.state, MissionStatus::SUCCEEDED);
        EXPECT_GE(course->referee.score(), 6000.0);
    }
}

TEST_F(MissionTest, APoseResetTurnsTheDoubtAboutTheGateWithIt) {
    // 0.8 m left of its middle, known to 5 cm that way and to 1.5 m along it: the left lane.
    Prop gate = make_prop("gate", {3.0, 0.0, 0.0, -0.2}, 0);
    gate.pose.covariance[0] = 1.5 * 1.5;
    gate.pose.covariance[7] = 0.05 * 0.05;
    props_said = {gate};
    Scenario scenario = scenario_of("map=0 drift=0 unseen=ALL gate_x=3 gate_y=30 gate_yaw=0");
    scenario.meanwhile = [this, zeroed = false](double) mutable {
        if (status.task == "turned" && !std::exchange(zeroed, true)) {
            reset_pose();
        }
    };
    EXPECT_TRUE(run(R"(<Sequence><Move x="9.0" y="0.8" yaw="1.5708" tolerance="0.1"/>
                         <Task name="turned"><Wait msec="3000"/></Task><LaneTaken through="{through}" left="{left}"/>
                         <ScriptCondition code="through &gt; 0.95 &amp;&amp; left &gt; 0.95"/></Sequence>)",
                    scenario));
}

TEST_F(MissionTest, WhileSubControlIsGoneTheMissionWaitsAndNothingRunsOutButTheRun) {
    Scenario scenario = scenario_of("map=0 drift=0 unseen=ALL");
    scenario.mission = R"(<Move x="0.0" y="6.0" timeout_msec="20000"/>)";
    start(scenario);
    release();
    pass(5.0);
    lose_sub_control(15.0);
    pass(1.0);
    const std::size_t before = commands.size();
    pass(13.0);
    EXPECT_EQ(commands.size(), before) << "nobody is there to take it up";
    EXPECT_TRUE(warns("paused, waiting for sub_control"));
    EXPECT_TRUE(until([this] { return ended(); }));
    EXPECT_EQ(status.state, MissionStatus::SUCCEEDED);
    EXPECT_NEAR(course->hull.pose.y, 6.0, 0.25);
    EXPECT_GT(status.elapsed, 25.0);
}

TEST_F(MissionTest, TheStatusSaysWhatIsWrong) {
    start(scenario_of("mission=gate dvl_period=60 dvl_off=8 dark_from=8"));
    release();
    pass(5.0);
    EXPECT_TRUE(warns("x and y are not measured (no DVL)"));
    EXPECT_FALSE(warns("vision/props"));
    pass(8.0);
    EXPECT_FALSE(warns("not measured"));
    EXPECT_TRUE(warns("vision/props silent for"));
}

TEST_F(MissionTest, AKillEndsTheRunWhateverItDoes) {
    // check_command() fails if the mission says another word to the vehicle.
    bool is_released_at_once = false;
    for (const double moment : MOMENTS) {
        SCOPED_TRACE(moment);
        start(scenario_of("drift=0"));
        release();
        pass(moment);
        kill();
        EXPECT_TRUE(ended());
        EXPECT_EQ(status.state, MissionStatus::STOPPED);
        if (!std::exchange(is_released_at_once, !is_released_at_once)) {
            pass(2.0);
            continue;
        }
        release();
        EXPECT_TRUE(until([this] { return !commands.empty(); }, 2.0));
        EXPECT_NEAR(status.elapsed, 0.0, 0.1) << "another run, from its beginning";
    }
}

TEST_F(MissionTest, InterruptedItStopsTheVehicleBeforeItGoes) {
    for (const double moment : {15.0, 60.0, 172.0}) {
        SCOPED_TRACE(moment);
        start(scenario_of("drift=0"));
        release();
        pass(moment);
        const bool at_the_surface = course->hull.pose.z > course->scenario.ceiling;
        interrupt();
        EXPECT_TRUE(until([this] { return ended(); }, 1.0));
        EXPECT_EQ(status.state, MissionStatus::STOPPED);
        EXPECT_TRUE(at_the_surface ? lets_go() : holds());
        EXPECT_TRUE(focus.empty()) << "sub_vision still looks for what its last task wanted";
    }
}

TEST_F(MissionTest, WhoeverLetsGoOfTheVehicleEndsTheRun) {
    MotionSetpoint limp;
    limp.mode.fill(MotionSetpoint::EFFORT);
    MotionSetpoint held = limp;
    held.mode[2] = MotionSetpoint::HOLD;
    for (const bool heard : {true, false}) {
        SCOPED_TRACE(heard);
        start(scenario_of("drift=0"));
        release();
        pass(10.0);
        command(held);
        pass(1.0);
        ASSERT_FALSE(ended()) << "somebody holds it, which is no reason to stop";
        command(limp, heard);
        EXPECT_TRUE(until([this] { return ended(); }, 2.0));
        EXPECT_EQ(status.state, MissionStatus::STOPPED);
        EXPECT_TRUE(lets_go()) << "once more, after a command that was on its way";
    }
}

TEST_F(MissionTest, LettingGoIsSaidUntilSubControlHearsIt) {
    start(scenario_of("mission=qualification"));
    release();
    ASSERT_TRUE(
        until([this] { return !commands.empty() && commands.back().mode[2] == MotionSetpoint::EFFORT; }, 200.0));
    pass(4.8);
    ASSERT_FALSE(ended());
    lose_sub_control(3.0);
    ASSERT_TRUE(until([this] { return ended(); }, 20.0));
    EXPECT_TRUE(until([this] { return is_let_go(); }, 10.0));
    EXPECT_TRUE(until(
        [this] { return waiting_status.warnings == std::vector<std::string>{"waiting for the kill switch release"}; },
        2.0));
}

struct Missing {
    const char* name;
    const char* topic;
    const char* says;
};

class Beginnings : public MissionTest, public ::testing::WithParamInterface<Missing> {};

INSTANTIATE_TEST_SUITE_P(Without, Beginnings,
                         ::testing::Values(Missing{"ARelease", "kill_switch", "the kill switch release"},
                                           Missing{"AnArmedVehicle", "control/status", "sub_control to arm"},
                                           Missing{"ItsErrors", "control/error", "sub_control (control/error)"},
                                           Missing{"AZeroedPose", "control/pose_reset", "the last pose reset"},
                                           Missing{"WhereThatIs", "odometry/filtered", "the zeroed pose"},
                                           Missing{"ATime", "/clock", "the simulator's time"}),
                         NAME);

TEST_P(Beginnings, WaitAndSayWhatFor) {
    silent = {GetParam().topic};
    start(scenario_of("mission=gate"));
    release();
    pass(3.0);
    EXPECT_EQ(status.state, MissionStatus::WAITING);
    EXPECT_TRUE(warns(std::string("waiting for ") + GetParam().says)) << ::testing::PrintToString(status.warnings);
    EXPECT_TRUE(commands.empty());
    silent.clear();
    say_again();
    EXPECT_TRUE(until([this] { return !commands.empty(); }, 2.0));
    EXPECT_EQ(status.state, MissionStatus::RUNNING);
    EXPECT_NEAR(status.elapsed, 0.0, 0.1) << "and only now the run's time begins";
}

TEST_F(MissionTest, AKillBeforeTheRunBeganLeavesItToTheNextRelease) {
    silent = {"control/status"};
    start(scenario_of("mission=gate"));
    release();
    pass(4.0);
    kill();
    pass(3.0);
    silent.clear();
    EXPECT_TRUE(commands.empty());
    release();
    EXPECT_TRUE(until([this] { return !commands.empty(); }, 2.0));
    EXPECT_EQ(status.state, MissionStatus::RUNNING);
    EXPECT_NEAR(status.elapsed, 0.0, 0.1) << "from the beginning";
}

TEST_F(MissionTest, AMissionThatDoesNotLoadIsNotFlown) {
    for (const char* mission :
         {"no_such_mission", "/no/such/mission.xml", "<Move x=/>", "<NoSuchNode/>", R"(<SubTree ID="NoSuchTree"/>)"}) {
        Scenario scenario;
        scenario.mission = mission;
        EXPECT_THROW(start(scenario), std::exception) << mission << ": in the water would be too late to find out";
    }
}

TEST_F(MissionTest, OneThatTakesOverDoesNothingTwiceAndGivesUpWhatBroughtTheLastTwoDown) {
    Scenario scenario;
    scenario.mission = R"(<Sequence>
          <Task name="gate"><Sequence><DropMarker id="0"/><Script code="@role := 'SEARCH'; @home_x := 4.5"/></Sequence></Task>
          <DropMarker id="0"/>
          <ForceSuccess><Task name="bins"><Task name="search"><Wait msec="60000"/></Task></Task></ForceSuccess>
          <Task name="home"><ScriptCondition code="@role == 'SEARCH' &amp;&amp; @home_x == 4.5"/></Task>
        </Sequence>)";
    start(scenario);
    release();
    for (int deaths = 0; deaths < 2; ++deaths) {
        pass(5.0);
        EXPECT_EQ(status.task, "search");
        crash();
        pass(3.0);
        replace();
    }
    ASSERT_TRUE(until([this] { return ended(); }, 5.0));
    EXPECT_EQ(status.state, MissionStatus::SUCCEEDED);
    EXPECT_EQ(task("gate"), TaskStatus::SUCCEEDED);
    EXPECT_EQ(task("search"), TaskStatus::FAILED);
    EXPECT_EQ(std::ranges::count(servos, "open marker_0"), 1);
    EXPECT_NEAR(status.elapsed, 16.0, 1.0) << "the run's clock went on";
}

TEST_F(MissionTest, OneThatTakesOverAfterAnotherReleaseBeginsAnew) {
    Scenario scenario = scenario_of("drift=0 unseen=ALL gate_x=3 gate_y=6");
    scenario.mission = R"(<Sequence><Task name="ahead"><Move frame="start" x="2.0" y="0.0" tolerance="0.05"/></Task>
                                    <Wait msec="60000"/></Sequence>)";
    start(scenario);
    release();
    ASSERT_TRUE(until([this] { return task("ahead") == TaskStatus::SUCCEEDED; }));
    reset_pose();
    pass(1.0);
    crash();
    kill();
    pass(1.0);
    replace();
    pass(1.0);
    release();
    pass(1.0);
    EXPECT_LT(status.elapsed, 1.5) << "the time of the first run is not taken off";
    pass(15.0);
    EXPECT_EQ(task("ahead"), TaskStatus::SUCCEEDED);
    EXPECT_NEAR(course->hull.pose.x, 4.0, 0.1);
}
