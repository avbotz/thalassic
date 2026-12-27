// What a tree's author relies on: the nodes that trees are built of, each in a small tree of its own, judged by where
// the vehicle goes, what the servos were asked, and whether the tree succeeds.

#include "fixture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>

namespace {

// The map has everything where it is, and the vehicle knows where that is. Nothing stands ahead of it.
Scenario exact(const std::string &words = "") {
    return scenario_of("map=0 drift=0 unseen=ALL gate_x=3 gate_y=6 gate_yaw=0 " + words);
}

}  // namespace

// --- Where a Move leads

struct Goal {
    const char *name;
    const char *tree;
    const char *frame;  // a prop's, or "start"
    Place there;        // in it
    const char *scenario = "";
    Place tool = {};  // of the vehicle, that is to be there
};

class Goals : public MissionTest, public ::testing::WithParamInterface<Goal> {};

INSTANTIATE_TEST_SUITE_P(
    Move, Goals,
    ::testing::Values(
        Goal{
            "InOdom", R"(<Move x="2.0" y="1.0" z="-1.3" yaw="0.5" tolerance="0.05"/>)", "start", {2.0, 1.0, 0.5, -1.3}},
        Goal{"TowardsTheGateHoweverItWasPutDown",
             R"(<Move frame="start" x="1.0" y="0.5" yaw="0.0" tolerance="0.05"/>)",
             "start",
             {1.0, 0.5, 0.0, -1.0},
             "turned=-2.0 gate_y=0"},
        Goal{"FromTheLastTargetAlongItsHeading",
             R"(<Sequence><Move x="1.0" y="0.0" yaw="1.5708" tolerance="0.2"/>
                <Move frame="relative" x="1.0" y="0.5" z="-0.3" yaw="-0.5" tolerance="0.05"/></Sequence>)",
             "start",
             {0.5, 1.0, 1.0708, -1.3}},
        Goal{"InFrontOfAProp",
             R"(<Move frame="gate" x="-1.0" y="0.7" z="-0.9" yaw="0.0" tolerance="0.05"/>)",
             "gate",
             {-1.0, 0.7, 0.0, -0.9},
             "gate_yaw=0.6"},
        Goal{"AlongOneAxisOfItAlone",
             R"(<Sequence><Move frame="gate" x="-2.0" y="0.6" yaw="0.5" tolerance="0.05"/>
                <Move frame="gate" x="-0.8" tolerance="0.05"/></Sequence>)",
             "gate",
             {-0.8, 0.6, 0.5, -0.8},
             "gate_yaw=0.6"},
        Goal{"WithATool",
             R"(<Move frame="path_1" tool="dropper_0_link" x="0.0" y="0.0" z="0.5" yaw="1.0" tolerance="0.05"/>)",
             "path_1",
             {0.0, 0.0, 1.0, 0.5},
             "gate_x=-1 gate_y=1.5 shift=slalom_:5:5",
             {-0.3575, 0.193, 0.0, -0.115}},
        Goal{"LookingWhereItGoes",
             R"(<Move x="-1.5" y="1.5" face="true" tolerance="0.05"/>)",
             "start",
             {-1.5, 1.5, 2.3562, -1.0}},
        Goal{"AroundWhatStandsInTheWay",
             R"(<Move frame="gate" x="1.2" y="0.1" around="true" tolerance="0.05"/>)",
             "gate",
             {1.2, 0.1, 0.0, -0.8},
             "gate_x=2.5 gate_y=0"},
        Goal{"NoDeeperThanTheFloor",
             R"(<Move z="-5.0" tolerance="0.05"/>)",
             "start",
             {0.0, 0.0, 0.0, -1.5},
             "floor=-1.5"},
        Goal{"NoHigherThanTheCeiling",
             R"(<Move z="0.0" tolerance="0.05"/>)",
             "start",
             {0.0, 0.0, 0.0, -0.7},
             "ceiling=-0.7"}),
    NAME);

TEST_P(Goals, AreReached) {
    const Goal &goal = GetParam();
    ASSERT_TRUE(run(goal.tree, exact(goal.scenario)));
    const Place start = {};
    const Place &frame = std::string(goal.frame) == "start" ? start : course->props.at(goal.frame);
    const Place there = to_frame(frame, from_frame(course->hull.pose, goal.tool));
    EXPECT_NEAR(there.x, goal.there.x, 0.07);
    EXPECT_NEAR(there.y, goal.there.y, 0.07);
    EXPECT_NEAR(there.z, goal.there.z, 0.07);
    EXPECT_NEAR(wrap(there.yaw - goal.there.yaw), 0.0, 0.09);
    EXPECT_TRUE(course->hull.hits.empty()) << course->hull.hits.begin()->first;
}

// --- How it ends

struct Ending {
    const char *name;
    const char *tree;
    const char *scenario;
    bool succeeds;
    double from, to;  // s, that it takes
};

class Endings : public MissionTest, public ::testing::WithParamInterface<Ending> {};

INSTANTIATE_TEST_SUITE_P(
    Move, Endings,
    ::testing::Values(
        Ending{"NotThereInTime", R"(<Move x="9.0" y="0.0" timeout_msec="3000"/>)", "", false, 3.0, 3.3},
        Ending{"NearEnoughWhenTimeIsUp", R"(<Move x="1.0" y="0.0" timeout_msec="1500" loose_tolerance="0.8"/>)", "",
               true, 1.5, 1.8},
        Ending{"NotNearEnough", R"(<Move x="1.0" y="0.0" timeout_msec="1500" loose_tolerance="0.4"/>)", "", false, 1.5,
               1.8},
        Ending{"Slowly", R"(<Move x="3.0" y="0.0" speed="0.2"/>)", "", true, 22.0, 40.0},
        // Long before its time would be up; it has backed off by then.
        Ending{"Held", R"(<Move x="9.0" y="0.0"/>)", "caught=2:99", false, 10.0, 25.0},
        Ending{"HeldButOptional", R"(<Move x="9.0" y="0.0" optional="true"/>)", "caught=2:99", true, 10.0, 25.0},
        Ending{"WithoutTheDvlForAMoment", R"(<Move x="1.0" y="0.0"/>)", "dvl_period=60 dvl_off=6", true, 5.5, 12.0},
        Ending{"WithoutTheDvl", R"(<Move x="1.0" y="0.0"/>)", "dvl=0", false, 8.0, 9.0},
        Ending{"WithoutTheDvlByDeadReckoning", R"(<Move x="1.0" y="0.0" blind="true"/>)", "dvl=0", true, 2.0, 8.0},
        Ending{"ToWhatNobodyKnows", R"(<Move frame="buoy" x="0.0" y="0.0"/>)", "", false, 0.0, 0.1},
        Ending{"ToAnEntryThatNobodySet", R"(<Move x="{@nowhere}" y="0.0"/>)", "", false, 0.0, 0.1},
        Ending{"Nowhere", "<Move/>", "", false, 0.0, 0.1},
        Ending{"TooFast", R"(<Move x="1.0" y="0.0" speed="1.5"/>)", "", false, 0.0, 0.1},
        Ending{"WithAToolItHasNot", R"(<Move frame="gate" x="-1.0" tool="laser_link"/>)", "", false, 0.0, 0.1},
        Ending{"AroundWithATool", R"(<Move frame="gate" x="-1.0" tool="dropper_0_link" around="true"/>)", "", false,
               0.0, 0.1}),
    NAME);

TEST_P(Endings, AreAsPromisedAndTheVehicleHolds) {
    const Ending &ending = GetParam();
    EXPECT_EQ(run(ending.tree, exact(ending.scenario)), ending.succeeds);
    EXPECT_GE(status.elapsed, ending.from - 0.1);
    EXPECT_LE(status.elapsed, ending.to);
    EXPECT_TRUE(holds());
    if (ending.to < 1.0) {
        EXPECT_EQ(commands.size(), 1u) << "only the stop at the end";
    }
}

TEST_F(MissionTest, AMoveSettlesUntilTheVehicleIsStill) {
    ASSERT_TRUE(run(R"(<Move x="1.0" y="0.5" yaw="1.0" tolerance="0.1" settle_msec="1000"/>)", exact()));
    const Place &velocity = course->hull.velocity;
    EXPECT_LT(std::hypot(velocity.x, velocity.y, velocity.z), 0.03);
    EXPECT_LT(std::hypot(course->hull.pose.x - 1.0, course->hull.pose.y - 0.5), 0.1);
}

TEST_F(MissionTest, WhatItRanIntoItGoesAroundTheNextTime) {
    // A pole 1.5 m ahead that nobody knows of. It is caught by that, backs out, and passes on one side of it.
    EXPECT_TRUE(run(R"(<RetryUntilSuccessful num_attempts="2"><Move x="3.5" y="0.0" face="true" around="true"/>
                       </RetryUntilSuccessful>)",
                    exact("shift=slalom_:-7.87:-7.75")));
    EXPECT_TRUE(course->hull.hits.contains("slalom_3"));
    EXPECT_LT(course->hull.touched["slalom_3"], 12.0);
}

TEST_F(MissionTest, CaughtFromTheSideItBacksOutStraightAstern) {
    // As by a pole between the plates of its frame: it goes sideways, and from 2 m on only ahead and astern are free.
    Scenario scenario = exact();
    scenario.meanwhile = [this, caught = false](double) mutable {
        Place &pose = course->hull.pose;
        caught = caught || pose.x > 2.0;
        pose.x = caught ? 2.0 : pose.x;
    };
    EXPECT_FALSE(run(R"(<Sequence><Move yaw="1.5708"/><Move x="9.0" y="0.0"/></Sequence>)", scenario));
    EXPECT_LT(course->hull.pose.y, -0.2);
}

TEST_F(MissionTest, WhatSubControlRejectsFailsAtOnce) {
    rejects = true;
    EXPECT_FALSE(run(R"(<Move x="1.0" y="0.0"/>)", exact()));
    EXPECT_LT(status.elapsed, 0.2);
}

TEST_F(MissionTest, AnEndlessRetryLetsTheWorldGoOn) {
    Scenario scenario = exact();
    props_said = std::vector<Prop>{};
    scenario.meanwhile = [this](const double t) {
        if (t > 3.0) {
            props_said = {make_prop("path_1", {1.0, 0.0, 0.0, -1.7})};
        }
    };
    EXPECT_TRUE(run(R"(<RetryUntilSuccessful num_attempts="-1"><Move frame="path_1" x="0.0" y="0.0"/>
                       </RetryUntilSuccessful>)",
                    scenario));
    EXPECT_NEAR(course->hull.pose.x, 1.0, 0.25);
}

// --- Following a prop

TEST_F(MissionTest, AMoveFollowsThePropAndGivesUpIfThatIsAnother) {
    struct Case {
        const char *what;
        std::vector<Prop> said;  // one after the other, 2 s each
        const char *more;        // ports
        bool succeeds;
        double x;  // m, where it ends
    };
    const auto gate = [](const double x, const unsigned times_seen, const unsigned id) {
        return make_prop("gate", {x, 0.0, 0.0, -0.2}, times_seen, id);
    };
    const std::vector<Case> cases = {
        {"it is seen a little further on", {gate(4.0, 10, 1), gate(4.6, 12, 1)}, "", true, 3.6},
        {"on the map, and then seen", {gate(4.0, 0, 0), gate(5.2, 6, 3)}, "", true, 4.2},
        {"lost from sight, and mapped elsewhere", {gate(4.0, 10, 1), gate(5.5, 0, 0)}, "", true, 3.0},
        {"tracked anew in its place", {gate(4.0, 10, 1), gate(4.3, 5, 2)}, "", true, 3.3},
        {"the next course's by the same name", {gate(4.0, 10, 1), gate(4.0, 5, 2), gate(5.5, 9, 3)}, "", false, 1.2},
        {"further off than allowed",
         {gate(4.0, 10, 1), gate(4.3, 10, 1), gate(4.5, 10, 1)},
         R"(max_shift="0.4")",
         false,
         1.2},
    };
    for (const auto &[what, said, more, succeeds, x] : cases) {
        SCOPED_TRACE(what);
        Scenario scenario = exact("speed=0.3");
        scenario.meanwhile = [this, &said = said](const double t) {
            props_said = {said[std::min(static_cast<std::size_t>(t / 2.0), said.size() - 1)]};
        };
        props_said = {said.front()};
        const std::string tree = std::string(R"(<Move frame="gate" x="-1.0" y="0.0" tolerance="0.1" )") + more + "/>";
        EXPECT_EQ(run(tree, scenario), succeeds);
        EXPECT_NEAR(course->hull.pose.x, x, succeeds ? 0.12 : 0.5);
        EXPECT_TRUE(holds());
        props_said.reset();
    }
}

// --- Turning

TEST_F(MissionTest, ASpinTurnsByAsMuchAndAsFastAsItIsTold) {
    double fastest = 0.0, turned = 0.0, before = 0.0;
    Scenario scenario = exact();
    scenario.meanwhile = [&](double) {
        const Place &pose = course->hull.pose;
        turned += wrap(pose.yaw - std::exchange(before, pose.yaw));
        // sub_control turns to the final heading as fast as it can, over the last 0.4 rad.
        fastest = turned > -2.6 ? std::max(fastest, std::fabs(course->hull.velocity.yaw)) : fastest;
    };
    ASSERT_TRUE(run(R"(<Sequence><Spin yaw="-3.0" rate="0.4"/><Move x="0.5" y="0.0"/></Sequence>)", scenario));
    EXPECT_NEAR(fastest, 0.4, 0.02);
    EXPECT_NEAR(turned, -3.0, 0.03);
}

TEST_F(MissionTest, WholeTurnsUndoTheOnesBefore) {
    // The gyro's scale error adds up with them. A part of a turn goes the way that it is given.
    std::vector<double> turned = {0.0};
    double before = 0.0;
    Scenario scenario = exact();
    scenario.meanwhile = [&](double) {
        const double yaw = course->hull.pose.yaw;
        turned.push_back(turned.back() + wrap(yaw - std::exchange(before, yaw)));
    };
    ASSERT_TRUE(
        run(R"(<Sequence><Spin/><Spin/><Spin yaw="13.3518" rate="1.0"/><Spin yaw="-0.7854"/></Sequence>)", scenario));
    EXPECT_NEAR(*std::ranges::max_element(turned), 13.3518, 0.15);
    EXPECT_GT(*std::ranges::min_element(turned), -0.1);
    EXPECT_NEAR(turned.back(), 13.3518 - 0.7854, 0.1);
}

TEST_F(MissionTest, ASpinThatHardlyTurnsIsStuck) {
    Scenario scenario = exact();
    scenario.meanwhile = [this, before = 0.0](double) mutable {
        // As one that slides along something.
        double &yaw = course->hull.pose.yaw;
        const double turned = wrap(yaw - before);
        yaw = before += std::fabs(before) > 1.0 ? std::clamp(turned, -5e-4, 5e-4) : turned;
    };
    EXPECT_FALSE(run("<Spin/>", scenario));
    EXPECT_LT(status.elapsed, 15.0);
    EXPECT_TRUE(holds());
}

TEST_F(MissionTest, AMoveAndASpinAtOnceDoNotDisturbEachOther) {
    ASSERT_TRUE(run(R"(<Parallel success_count="2" failure_count="1">
                         <Move x="1.5" y="0.0" z="-1.4" tolerance="0.05"/><Spin yaw="7.0" rate="1.0"/></Parallel>)",
                    exact()));
    EXPECT_NEAR(course->hull.pose.x, 1.5, 0.06);
    EXPECT_NEAR(course->hull.pose.z, -1.4, 0.06);
    EXPECT_NEAR(wrap(course->hull.pose.yaw - 7.0), 0.0, 0.1);
}

TEST_F(MissionTest, ASpiralCoversTheWaterAroundItAndLeavesOutWhatIsInItsWay) {
    // The poles are 2 m ahead: seen, or found by running into them.
    for (const bool seen : {true, false}) {
        SCOPED_TRACE(seen);
        Scenario scenario = exact("shift=slalom_:-3.37:-7.41");
        scenario.unseen = {seen ? "gate" : ""};
        Place most, least;
        scenario.meanwhile = [&](double) {
            const Place &pose = course->hull.pose;
            most = {std::max(most.x, pose.x), std::max(most.y, pose.y)};
            least = {std::min(least.x, pose.x), std::min(least.y, pose.y)};
        };
        EXPECT_FALSE(
            run(R"(<Sequence><Move z="-1.2"/><Spiral spacing="0.7" timeout_msec="60000"/></Sequence>)", scenario))
            << "it ends by failing";
        EXPECT_NEAR(status.elapsed, 62.0, 3.0);
        EXPECT_LT(course->hull.touched["slalom_1"], seen ? 0.1 : 20.0);
        EXPECT_GT(most.y, 1.3);
        EXPECT_LT(least.y, -1.3);
        EXPECT_LT(least.x, -0.9);
    }
}

// --- The surface

TEST_F(MissionTest, ItSurfacesOnlyInTheOctagonAndNotUnderAnything) {
    struct Case {
        const char *what;
        const char *tree;
        const std::string gate;  // where it stands, and with it the octagon
        std::function<void(Place &)> disturb;
        bool succeeds;
        double z;  // m, in the end
    };
    const std::string here = "gate_x=-15.68 gate_y=-4.37";  // the octagon is
    for (const auto &[what, tree, gate, disturb, succeeds, z] : std::vector<Case>{
             {"inside", R"(<Surface hold_msec="3000"/>)", here, {}, true, Hull::AFLOAT},
             {"outside", "<Surface/>", "", {}, false, -1.0},
             {"outside, but told to", R"(<Surface anywhere="true"/>)", "", {}, true, Hull::AFLOAT},
             {"under something", "<Surface/>", here, [](Place &pose) { pose.z = std::min(pose.z, -0.8); }, false, -0.8},
             {"drifting out", "<Surface/>", here,
              [](Place &pose) {
                  if (pose.z > -0.8) {
                      pose.x += 0.05;
                      pose.y += 0.05;
                  }
              },
              false, -0.55},
         }) {
        SCOPED_TRACE(what);
        Scenario scenario = exact(gate);
        double up = 0.0;
        scenario.meanwhile = [&, &disturb = disturb](double) {
            if (disturb) {
                disturb(course->hull.pose);
            }
            up += course->hull.pose.z > -0.35 ? DT : 0.0;
        };
        EXPECT_EQ(run(tree, scenario), succeeds);
        for (int i = 0; i < 100; ++i) {
            course->step();
        }
        EXPECT_NEAR(course->hull.pose.z, z, 0.12);
        if (succeeds) {
            EXPECT_GT(up, 3.0);
            EXPECT_TRUE(lets_go()) << "divers may come near";
        } else {
            EXPECT_EQ(std::ranges::any_of(commands, &MotionSetpoint::surfacing), gate == here);
        }
    }
}

// --- Props

struct Wait {
    const char *name;
    const char *tree;
    // Times seen, and id, of bin_SURVEY_1: the first before the tree begins, and the others one after the other.
    std::vector<std::array<unsigned, 2>> said;
    int ends_with;  // which of them, or -1: it fails when its time is up
};

class Waits : public MissionTest, public ::testing::WithParamInterface<Wait> {};

INSTANTIATE_TEST_SUITE_P(
    WaitForProp, Waits,
    ::testing::Values(
        Wait{"ForEnoughSightings", R"(<WaitForProp prop="bin_SURVEY_1"/>)", {{0, 0}, {2, 1}, {4, 1}, {5, 1}}, 3},
        Wait{"OrTheMapWillDo", R"(<WaitForProp prop="bin_SURVEY_1" min_seen="0"/>)", {{0, 0}, {5, 1}}, 0},
        Wait{"ForAnyOfAKind", R"(<WaitForProp prop="bin_*"/>)", {{4, 1}, {5, 1}}, 1},
        Wait{"ForNoOther", R"(<WaitForProp prop="bin"/>)", {{4, 1}, {9, 1}}, -1},
        Wait{"ForFreshOnes", R"(<WaitForProp prop="bin_SURVEY_1" fresh="10"/>)", {{200, 1}, {209, 1}, {210, 1}}, 2},
        Wait{"AnotherTrackIsAllFresh",
             R"(<WaitForProp prop="bin_SURVEY_1" fresh="10"/>)",
             {{200, 1}, {9, 2}, {10, 2}},
             2},
        // One that was only known by its neighbours has their count, until it is seen itself.
        Wait{"ACountThatFallsBeginsAnew",
             R"(<WaitForProp prop="bin_SURVEY_1" fresh="3"/>)",
             {{200, 1}, {6, 1}, {8, 1}, {9, 1}},
             3}),
    NAME);

TEST_P(Waits, EndAtTheRightSighting) {
    constexpr double EVERY = 3.0 * Vision::LOOK;  // s, from one to the next
    const Wait &wait = GetParam();
    const auto say = [&](const std::size_t which) {
        const auto [times_seen, id] = wait.said[std::min(which, wait.said.size() - 1)];
        props_said = {make_prop("bin_SURVEY_1", {3.0, 0.0, 0.0, -1.5}, times_seen, id)};
    };
    say(0);
    Scenario scenario = exact();
    scenario.meanwhile = [&, began = NEVER](const double t) mutable {
        began = status.state == MissionStatus::RUNNING ? std::min(began, t) : NEVER;
        say(t > began ? static_cast<std::size_t>((t - began) / EVERY) : 0);
    };
    EXPECT_EQ(run(wait.tree, scenario), wait.ends_with >= 0);
    const double end = wait.ends_with >= 0 ? wait.ends_with * EVERY : 5.0;
    EXPECT_GE(status.elapsed, end - 0.01);
    EXPECT_LE(status.elapsed, end + (wait.ends_with == 0 ? 0.01 : 0.35));
}

TEST_F(MissionTest, ATreeAsksForTheNearestPropThatWillDo) {
    // One behind it, one only on the map, one well off to the side.
    Prop uncertain = make_prop("octagon", {5.0, 0.0}, 0);
    // 0.6 m across the line it was seen along, 0.1 m along it, and that at 45 degrees.
    uncertain.pose.covariance[0] = uncertain.pose.covariance[7] = 0.185;
    uncertain.pose.covariance[1] = uncertain.pose.covariance[6] = 0.175;
    Prop gate = make_prop("gate", {5.0, 2.0, PI / 2.0, -0.2});
    add_label(gate, "left_panel", "SEARCH");
    props_said = {uncertain, gate, make_prop("slalom_1", {-2.0, 0.0}), make_prop("slalom_2", {3.0, 0.0}, 0),
                  make_prop("slalom_3", {3.0, 4.0})};
    // What to ask, and the answer that it leaves in {it}. A task for each compares them.
    const std::vector<std::pair<const char *, const char *>> asked = {
        {R"(<PropSeen prop="slalom_*" found="{it}"/>)", "slalom_1"},
        {R"(<PropSeen prop="slalom_*" ahead="true" found="{it}"/>)", "slalom_3"},
        {R"(<PropSeen prop="slalom_*" ahead="true" min_seen="0" found="{it}"/>)", "slalom_2"},
        {R"(<PropSeen prop="slalom_*" ahead="true" within="4.0" found="{it}"/>)", ""},
        {R"(<PropSeen prop="slalom" found="{it}"/>)", ""},
        {R"(<PropSeen prop="octagon" found="{it}"/>)", ""},
        {R"(<PropSeen prop="octagon" min_seen="0" max_sigma="0.7" found="{it}"/>)", "octagon"},
        {R"(<PropSeen prop="octagon" min_seen="0" max_sigma="0.5" found="{it}"/>)", ""},
        {R"(<ReadLabel prop="gate" label="left_panel" value="{it}"/>)", "SEARCH"},
        {R"(<ReadLabel prop="gate" label="right_panel" value="{it}"/>)", ""},
        {R"(<Sequence><Locate prop="slalom_1" frame="gate" x="{x}" y="{y}"/>
              <ScriptCondition code="x &lt; -1.99 &amp;&amp; x &gt; -2.01 &amp;&amp; y &gt; 6.99 &amp;&amp; y &lt; 7.01"/>
              <Script code="it := 'there'"/></Sequence>)",
         "there"},
        {R"(<Sequence><Locate prop="table" frame="gate" x="{x}" y="{y}"/><Script code="it := 'there'"/></Sequence>)",
         ""},
    };
    std::string tree = "<Sequence>";
    for (std::size_t i = 0; i < asked.size(); ++i) {
        tree += std::format(R"(<Script code="it := ''"/><ForceSuccess>{}</ForceSuccess>
                               <Task name="{}"><ScriptCondition code="it == '{}'"/></Task>)",
                            asked[i].first, i, asked[i].second);
    }
    EXPECT_TRUE(run(tree + "</Sequence>", exact())) << asked[status.tasks.size() - 1].first;
}

TEST_F(MissionTest, WhatWasSeenOutlivesTheProcessThatSawIt) {
    // It moves to 2 m in front of the gate, wherever that is by then.
    const auto say = [this](const double gate, const unsigned times_seen, const char *other) {
        props_said = {make_prop("gate", {gate, 0.0, 0.0, -0.2}, times_seen)};
        if (*other != '\0') {
            props_said->push_back(make_prop(other, {8.0, 0.0, 0.0, -1.5}, 3));
        }
    };
    say(4.0, 10, "path_1");
    Scenario scenario = exact();
    double first = 0.0;
    scenario.meanwhile = [&, step = 0](const double t) mutable {
        if (step == 0 && t > 1.0) {
            say(4.0, 10, "maybe_bin");  // it is not sure of that, and has dropped the path marker itself
        } else if (step == 1 && t > 2.0) {
            restart_vision();
            say(5.5, 0, "");  // back, it knows only the map
        } else if (step == 2 && t > 15.0) {
            first = course->hull.pose.x;
            say(4.6, 3, "");
        } else {
            return;
        }
        ++step;
    };
    EXPECT_TRUE(run(R"(<Sequence><Wait msec="3000"/>
                         <Inverter><PropSeen prop="maybe_bin" min_seen="1"/></Inverter>
                         <Inverter><PropSeen prop="path_1" min_seen="0"/></Inverter>
                         <Move frame="gate" x="-2.0" y="0.0" tolerance="0.05"/><Wait msec="13000"/>
                         <Move frame="gate" x="-2.0" y="0.0" tolerance="0.05"/></Sequence>)",
                    scenario));
    EXPECT_NEAR(first, 2.0, 0.06);
    EXPECT_NEAR(course->hull.pose.x, 2.6, 0.06);
}

// --- Tasks

TEST_F(MissionTest, ATaskIsBoundedInTimeAndDoneOnce) {
    Scenario scenario = exact("run_time=60");
    std::vector<std::vector<std::string>> looked_for;  // by the models, one after the other
    scenario.meanwhile = [&](double) {
        if (looked_for.empty() || looked_for.back() != focus) {
            looked_for.push_back(focus);
        }
    };
    ASSERT_TRUE(run(R"(<Sequence>
          <Task name="done" props="gate"><Sequence>
            <Task name="inside" props="slalom_*;path_1"><Wait msec="1000"/></Task><Wait msec="1000"/></Sequence></Task>
          <Inverter><Task name="broken"><Sequence><Wait msec="500"/><Script code="x := @not_set + 1"/></Sequence></Task>
          </Inverter>
          <Inverter><Task name="long" budget_sec="5"><Spin yaw="100"/></Task></Inverter>
          <Task name="done"><AlwaysFailure/></Task>
          <Inverter><Task name="broken"><AlwaysSuccess/></Task></Inverter>
          <Inverter><Task name="late" budget_sec="40" reserve_sec="40"><Wait msec="90000"/></Task></Inverter>
          <Inverter><Task name="too_late" budget_sec="100" reserve_sec="30"><Wait msec="90000"/></Task></Inverter>
          <Inverter><Task><AlwaysSuccess/></Task></Inverter>
        </Sequence>)",
                    scenario));
    ASSERT_EQ(status.tasks.size(), 6u);
    const auto expect = [this](const char *name, const std::uint8_t state, const double duration) {
        const auto found = std::ranges::find(status.tasks, name, &TaskStatus::name);
        ASSERT_NE(found, status.tasks.end()) << name;
        EXPECT_EQ(found->state, state) << name;
        EXPECT_NEAR(found->duration, duration, 0.15) << name;
    };
    expect("done", TaskStatus::SUCCEEDED, 2.0);
    expect("inside", TaskStatus::SUCCEEDED, 1.0);
    expect("broken", TaskStatus::FAILED, 0.5);
    expect("long", TaskStatus::TIMED_OUT, 5.0);
    expect("late", TaskStatus::TIMED_OUT, 12.5);   // until 40 s of the 60 are left
    expect("too_late", TaskStatus::SKIPPED, 0.0);  // under a quarter of its budget is
    EXPECT_TRUE(holds()) << "the spin was stopped";
    EXPECT_EQ(looked_for, (std::vector<std::vector<std::string>>{{}, {"slalom_*", "path_1"}, {"gate"}, {}}));
}

// --- The servos

TEST_F(MissionTest, WhatIsLetGoIsLetGoOnceAndShutAgain) {
    EXPECT_TRUE(run(R"(<Sequence><FireTorpedo id="0"/><FireTorpedo id="0"/><FireTorpedo id="1"/>
                         <DropMarker id="{@marker}"/><DropMarker id="{@marker}"/></Sequence>)",
                    exact()));
    EXPECT_EQ(servos,
              (std::vector<std::string>{"open torpedo_0", "close torpedo_0", "open torpedo_1", "close torpedo_1",
                                        "open marker_0", "close marker_0", "open marker_1", "close marker_1"}));
}

TEST_F(MissionTest, WhatDoesNotLetGoFailsAndMayBeTriedAgain) {
    const char *twice = R"(<RetryUntilSuccessful num_attempts="2"><FireTorpedo id="0"/></RetryUntilSuccessful>)";
    EXPECT_FALSE(run(twice, exact("fails=torpedo_0")));
    EXPECT_EQ(servos, (std::vector<std::string>{"open torpedo_0", "open torpedo_0"}));
    drivers = Drivers::ARE_MISSING;
    EXPECT_FALSE(run(twice, exact()));
    EXPECT_NEAR(status.elapsed, 4.0, 0.3);
    drivers = Drivers::SAY_NOTHING;
    EXPECT_FALSE(run(R"(<FireTorpedo id="0"/>)", exact()));
    EXPECT_NEAR(status.elapsed, 3.0, 0.2);
}

TEST_F(MissionTest, WhatADriverSaysLateStillCounts) {
    // The task runs out of time between the request and the answer.
    EXPECT_TRUE(run(R"(<Sequence><Inverter><Task name="bins" budget_sec="0.5"><DropMarker id="0"/></Task></Inverter>
                         <Wait msec="1500"/><DropMarker id="0"/></Sequence>)",
                    exact()));
    EXPECT_EQ(servos, std::vector<std::string>{"open marker_0"});
}
