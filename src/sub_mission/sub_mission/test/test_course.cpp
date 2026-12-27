// Whole missions over a simulated course, with things missing, seen late, seen wrong or only mapped, judged by a
// referee who goes by the handbook. MissionTest watches over what must hold in every tick of each. MISSION_LOG=1 shows
// what the mission does.
//
// The quick missions, by which a change of the trees is judged, are not a test but the same flights, scored:
//     FLIGHTS=<file, a scenario in each line> OUT=<file> test_course --gtest_filter=*QuickMissions

#include "fixture.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>

TEST_F(MissionTest, QuickMissions) {
    if (std::getenv("FLIGHTS") == nullptr) {
        GTEST_SKIP();
    }
    std::ifstream flights(std::getenv("FLIGHTS"));
    std::ofstream out(std::getenv("OUT"));
    for (std::string line; std::getline(flights, line);) {
        const Referee &flown = fly(scenario_of(line));
        out << line << " |";
        for (const auto &[name, award] : flown.awards) {
            out << ' ' << name << ':' << award.points;
        }
        out << " | total:" << flown.score() << " t:" << flown.time() << " lost_in:" << lost_in << std::endl;
    }
}

// What a scenario must be worth, in words:
//   slalom_:1800          at least so many points for all awards whose names begin so; a + between two adds them up
//   t:95                  over in less than so many seconds
//   rows:3                so many rows of the slalom passed, by either side
//   clean, safe           it ran into nothing; no breach ended a task
//   gate=TIMED_OUT        how a task ended
struct Flight {
    const char *name;
    // One in every line. The first line belongs to each of the others.
    const char *scenarios;
    const char *worth;
};

class Flights : public MissionTest, public ::testing::WithParamInterface<Flight> {
   protected:
    static std::vector<std::string> scenarios() {
        std::istringstream lines(GetParam().scenarios);
        std::string common;
        std::getline(lines, common);
        std::vector<std::string> all;
        for (std::string line; std::getline(lines, line);) {
            all.push_back(common + " " + line);
        }
        return all.empty() ? std::vector{common} : all;
    }

    void expect(const std::string &word, const Referee &flown) const {
        static const std::map<std::string, std::uint8_t> states = {{"SUCCEEDED", TaskStatus::SUCCEEDED},
                                                                   {"FAILED", TaskStatus::FAILED},
                                                                   {"TIMED_OUT", TaskStatus::TIMED_OUT},
                                                                   {"SKIPPED", TaskStatus::SKIPPED}};
        const std::size_t colon = word.find(':'), equals = word.find('=');
        if (word == "clean") {
            EXPECT_TRUE(course->hull.hits.empty()) << word;
        } else if (word == "safe") {
            EXPECT_EQ(lost_in, "");
        } else if (equals != std::string::npos) {
            EXPECT_EQ(task(word.substr(0, equals)), states.at(word.substr(equals + 1))) << word;
        } else if (word.starts_with("t:")) {
            EXPECT_LT(flown.time(), std::stod(word.substr(colon + 1)));
        } else if (word.starts_with("rows:")) {
            EXPECT_EQ(flown.rows.size(), std::stoul(word.substr(colon + 1)));
        } else {
            double points = 0.0;
            std::istringstream awards(word.substr(0, colon));
            for (std::string award; std::getline(awards, award, '+');) {
                points += flown.points(award);
            }
            EXPECT_GE(points, std::stod(word.substr(colon + 1))) << word;
        }
    }
};

TEST_P(Flights, AreWorthIt) {
    for (const std::string &words : scenarios()) {
        const Referee &flown = fly(scenario_of(words));
        SCOPED_TRACE(words + "\n" + flown.report());
        EXPECT_EQ(status.state, MissionStatus::SUCCEEDED) << "it comes to its end before the time is up";
        std::istringstream worth(GetParam().worth);
        for (std::string word; worth >> word;) {
            expect(word, flown);
        }
    }
}

const Flight SEEN[] = {
    // In turn by either lane, and with either role on the left.
    {"AnyCourseThatCanBeSeen", R"(moved=0.25
layout=A role=SEARCH seed=1
layout=C role=SURVEY seed=2
layout=D role=SEARCH swapped=1 seed=3
layout=M1 role=SURVEY swapped=1 seed=4
layout=M2 role=SEARCH seed=5
layout=M3 role=SURVEY seed=6
layout=M4 role=SEARCH swapped=1 seed=7
layout=semi_A role=SURVEY swapped=1 seed=8)",
     "gate:100 control:150 role:150 style:800 slalom_:1800 marker:1600 torpedo+sequence:2200 surface+image:1200 "
     "home:300 time:1000 clean"},
    {"FromAcrossThePool", "layout=across", "gate:100 slalom_:1800 marker:1600 torpedo:2000 surface:800 home:300 clean"},
    {"WithoutAMap", R"(map=-1 role=SEARCH
layout=A
layout=M1
layout=M4)",
     "gate:100 slalom_:1800 marker:1600 torpedo:2000 surface:800 clean"},
    // Another course's octagon is in sight before ours is.
    {"MurkyWaterBesideTheNextCourse", R"(map=-1 clarity=0.5 next_octagon=1
layout=C
layout=M2
layout=M3
layout=semi_A)",
     "gate:100 slalom_:1200 surface:800 home:300 safe"},
    {"OursNowhereToBeSeenItKeepsOutOfTheNextCourse",
     "layout=M2 map=-1 next_octagon=1 unseen=octagon unseen=image_ unseen=table", "home:300 safe"},
    {"TheCoinFlip", R"(mission=gate
turned=1.5708
turned=3.1416
turned=-1.5708 known=0
turned=3.1416 known=0)",
     "gate+control+coin:550 style:800 t:95"},
    {"AWrongMap", R"(map=2
layout=C
layout=M4 clarity=0.5)",
     "marker:1100 torpedo:2000 surface:800"},
    {"AGateFurtherAway", "map=-1 gate_range=20 gate_x=14 gate_y=0.5 gate_yaw=0", "slalom_:1800 clean"},
    // Not recognized at first, and to one side of where the crew said, or much further on.
    {"AGateThatWasMissed", R"(map=-1 turned=3.1416 late=gate:60 gate_y=0 gate_yaw=0
gate_x=2.85 head_err=-40
gate_x=9)",
     "gate:100 slalom_:1800 home:300"},
    {"AGateThatNobodyKnowsTheWayTo", "mission=gate layout=M4 map=-1 known=0 clarity=0.35 turned=3.1416", "gate:100"},
    {"TheCrewsWordIsAsGoodAsReadingThePanels", R"(mission=gate map=-1 panels=0
left_role=SURVEY
swapped=1 left_role=SEARCH unseen=gate unseen=slalom_)",
     "role:150"},
    {"ThePanelsGoBeforeTheCrewsWord", "mission=gate left_role=SEARCH", "role:150"},
    // Its role's panel is on the other side: it goes on with the lane's, by which the wrong crates are the right ones.
    {"AGuessedLaneMakesTheRole", "panels=0 role=SEARCH", "slalom_:1800 marker:600"},
    {"HeldAtTheGateForItsWholeTaskItPassesLater", "layout=M2 swapped=1 caught=15:310",
     "gate=TIMED_OUT role:150 marker:1600"},
    {"RowsNotFoundAtFirst", "map=-1 late=slalom_:150", "slalom_:1800 home:300 time:200"},
    {"APictureNobodyRecognizes", "unseen=image_", "image:400 home:300"},
    {"ABoardThatCannotBeRead", "board_read=0 swapped=1", "torpedo:2000"},
    // As the map is turned about the start by more than it admits to, in water in which it is seen from 3.2 m.
    {"ABoardFarToOneSide", "map=0 sigma=1.5 clarity=0.46 shift=torpedo_board:0:-2.8", "torpedo:2000"},
    // They hang on one frame, which is half a meter from where the map has it.
    {"CratesNobodySeesAreKnownByTheirNeighbours", R"(map=0 moved=0.5
layout=C unseen=bin_SURVEY_1 seed=1
layout=M2 unseen=bin_SURVEY_ seed=4)",
     "marker:1600"},
    {"OnlyTheOtherRolesCrates", "map=-1 unseen=bin_SURVEY_", "marker:600"},
    // What looks like it, on the way there or well off it, is nothing from close by.
    {"GhostsAreLookedAtAndForgotten", R"(map=-1
ghost=slalom_3:9.0:-5.0
ghost=bin_SURVEY_1:5.5:-1.5
ghost=torpedo_board:5.5:-1.5
ghost=octagon:9.0:-5.0)",
     "slalom_:1800 marker:1600 torpedo:2000 surface:800"},
};

INSTANTIATE_TEST_SUITE_P(Seen, Flights, ::testing::ValuesIn(SEEN), NAME);

const Flight UNSEEN[] = {
    {"Blind", "layout=C unseen=ALL turned=3.1416", "gate:100 slalom_:1000 safe"},
    {"BlindWithoutAMap", "mission=gate layout=M1 unseen=ALL map=-1 turned=-1.5708 gate_x=4.9 gate_y=0.4", "gate:100"},
    {"WhatIsNotThere", R"(map=-1
unseen=slalom_
unseen=bin_
unseen=torpedo_board unseen=opening_
unseen=path_)",
     "gate:100 surface:400 home:300"},
    // To one side of where the map has them, and at first a pole is in the way: half a gap further. Further on, the
    // hull is still between the first one's poles as it is passed by the map. Nearer, a pole is ahead before it has
    // lined up.
    {"RowsThatNobodySeesArePassedWhereTheyStand",
     R"(mission=slalom layout=M4 gate_x=-1.5 map=0 unseen=slalom_ unseen=path_ passed=1
shift=slalom_:0.0:-0.9
shift=slalom_:0.0:0.6
shift=slalom_:0.7:0.0
shift=slalom_:-0.8:-0.8)",
     "rows:3 t:90"},
    {"ADvlThatComesAndGoes", "dvl_period=60", "slalom_:1200 surface:800"},
    {"WithoutADvl", "dvl=0", "gate:100 slalom_:1200 torpedo:600 surface:800"},
    {"VisionThatDies", "kill_vision=100", "gate:100 surface:400"},
    {"WithNothingToLetGo", "fitted=", "slalom_:1800 surface:800 home:300 t:200"},
    {"WhatDoesNotLetGo", R"(
fails=torpedo_1
fails=marker_0)",
     "slalom_:1800 marker+torpedo:1600 surface:800 home:300"},
    {"TimeIsKeptForTheOctagon", "run_time=420 speed=0.3", "gate:100 surface:800 image:400"},
    {"ASlowVehicle", "layout=A speed=0.3", "gate:100 slalom_:1800 marker+torpedo:3000 surface:800 home:300"},
};

INSTANTIATE_TEST_SUITE_P(Unseen, Flights, ::testing::ValuesIn(UNSEEN), NAME);

// The missions for one thing, each from where it says that it begins.
const Flight ALONE[] = {
    {"Bins", "mission=bins passed=1 gate_x=-6 gate_y=1.7", "marker:1600 t:90"},
    {"Torpedoes", "mission=torpedoes passed=1 gate_x=-9.5 gate_y=-0.2", "torpedo+sequence:2200 t:60"},
    {"Octagon", "mission=octagon passed=1 gate_x=-12.7 gate_y=-4.4", "surface+image:1200 t:60 safe"},
    {"Home", "mission=home passed=1 gate_x=3.5 gate_yaw=3.1416", "home:300 t:60 clean"},
    {"PidTuning", "mission=pid_tuning", "t:60 clean"},
};

INSTANTIATE_TEST_SUITE_P(Alone, Flights, ::testing::ValuesIn(ALONE), NAME);

// Passed by dead reckoning from the other side of the pool, the gate may have been missed, or its other lane taken.
const Flight IN_DOUBT[] = {
    // A few degrees at 18 m are up to 2.8 m, and the gate is 3 m wide. Nobody sees it, blank as it is from behind.
    {"AFewDegreesOffAcrossThePool", R"(layout=across unseen=gate
head_err=-9
head_err=6)",
     "gate:100"},
    // By beside the gate on every try. That shows once the slalom has been seen, or not before the board.
    {"BesideTheGateNothingCounts", R"(layout=across unseen=gate head_err=20
seed=1
unseen=slalom_)",
     "gate:100 slalom_:1200 torpedo:2000 surface:800"},
    // It runs into a wall of the pool, or into the gate's leg.
    {"BetweenThePoolsWalls",
     R"(layout=across left_role=truth panels=0 recall=ALL:0.003 recall=gate:0.003 recall=panel:0 recall=bin_:0.01
pool=52 gate_x=17.4 gate_yaw=0.513 wall=61:4.65 wall=-29:4.27
pool=115 gate_x=17.8 gate_yaw=0.06 wall=0:3.8)",
     "gate:100"},
    // Sent through the left lane, but the bearing typed in is 8 degrees off: it takes the other one, and with it the
    // other role. What tells is the slalom, or else the board.
    {"TheLaneTakenTellsTheRole", R"(layout=M2 left_role=SURVEY map=0 drift=0 head_err=-8 late=ALL:45 unseen=gate
seed=1
unseen=slalom_)",
     "marker:1600 torpedo+sequence:2200 slalom_:1200"},
};

INSTANTIATE_TEST_SUITE_P(InDoubt, Flights, ::testing::ValuesIn(IN_DOUBT), NAME);

// What was not recognized when it was its turn is tried again, or waits for what makes its place surer.
const Flight SECOND_CHANCES[] = {
    {"WhatNobodySeesWaitsForTheBoard", R"(unseen=gate unseen=slalom_ unseen=bin_ unseen=path_ map=0 drift=0
layout=M2 head_err=8
layout=semi_A head_err=-7)",
     "torpedo:2000 slalom_:1200 surface:800"},
    {"NothingRecognizedAtTheBinsAndAtTheBoard", R"(map=-1
layout=semi_A dark_from=45 dark_to=150
layout=M2 dark_from=90 dark_to=220)",
     "torpedo:2000 surface:800 home:300"},
    // Its last bet: where the map has the octagon it surfaces, or 2 m beside it. A breach there costs nothing any more.
    {"ARoughMapIsBetOnLast", "sigma=1.2 unseen=octagon unseen=image_ unseen=table",
     "octagon=FAILED home:300 surface:400 safe"},
    {"AndCostsNothingIfItIsWrong", "sigma=1.2 unseen=octagon unseen=image_ unseen=table shift=octagon:0:2",
     "octagon=FAILED home:300 safe"},
};

INSTANTIATE_TEST_SUITE_P(SecondChances, Flights, ::testing::ValuesIn(SECOND_CHANCES), NAME);

// With a gripper, which the vehicle has not got.
const Flight WITH_A_GRABBER[] = {
    {"Objects", "layout=M3 moved=0.25 seed=8 grabber=1", "basket:2800 shown:1600 turns:1000 image:700 home:300 t:480"},
    {"ObjectsOnAShortClock", "run_time=420 grabber=1 too_high=-0.04", "basket:1400 turns:1000 home:300"},
    {"BasketsNobodyCanTellApart", "grabber=1 unseen=basket_ too_high=0.03", "basket:2000 turns:1000"},
};

INSTANTIATE_TEST_SUITE_P(WithAGrabber, Flights, ::testing::ValuesIn(WITH_A_GRABBER), NAME);

// --- The same course, seen differently

struct Twin {
    const char *name;
    const char *scenario;
    const char *twin;
};

class Twins : public MissionTest, public ::testing::WithParamInterface<Twin> {};

INSTANTIATE_TEST_SUITE_P(Course, Twins,
                         ::testing::Values(Twin{"MirroredByTheLeftLane", "layout=M1 drift=0", "mirrored=1"},
                                           Twin{"MirroredByTheRightLane",
                                                "layout=semi_A role=SEARCH drift=0 left_role=SURVEY", "mirrored=1"},
                                           Twin{"MirroredByTheMap",
                                                "layout=C map=0 drift=0 unseen=ALL left_role=SEARCH", "mirrored=1"},
                                           Twin{"StartedToTheLeft", "layout=M2 role=SEARCH drift=0", "turned=1.5708"},
                                           Twin{"StartedBackwards", "layout=M3 swapped=1 drift=0", "turned=3.1416"}),
                         NAME);

TEST_P(Twins, ScoreTheSame) {
    const auto awards = [this](const std::string &words) {
        std::map<std::string, double> points;
        for (const auto &[name, award] : fly(scenario_of(words)).awards) {
            if (award.points > 0.0 && name != "time" && name != "coin flip") {
                points[name] = award.points;
            }
        }
        return points;
    };
    const std::string scenario = GetParam().scenario;
    const auto first = awards(scenario);
    const double time = course->referee.time();
    EXPECT_EQ(awards(scenario + " " + GetParam().twin), first) << course->referee.report();
    EXPECT_NEAR(course->referee.time(), time, 15.0);
}

// --- Things that happen while it does something

TEST_F(MissionTest, WithSomethingInTheWayOfOneLaneItTakesTheOther) {
    Scenario scenario = scenario_of("mission=gate role=SEARCH");  // on the right
    scenario.meanwhile = [this](double) {
        const Place &gate = course->props.at("gate");
        Place &pose = course->hull.pose;
        if (to_frame(gate, pose).y < 0.0) {
            pose.x = std::min(pose.x, gate.x - 1.6);
        }
    };
    EXPECT_EQ(fly(scenario).role, "SURVEY");
    EXPECT_EQ(status.role, "SURVEY") << "the lane makes the role";
}

TEST_F(MissionTest, AStyleThatFailsCostsNothingElse) {
    Scenario scenario = scenario_of("mission=gate");
    scenario.meanwhile = [this](double) {
        if (status.task == "style") {
            course->hull.pose.yaw = 0.0;  // held by something
        }
    };
    EXPECT_GE(fly(scenario).points("gate"), 100.0);
    EXPECT_EQ(task("style"), TaskStatus::FAILED);
    EXPECT_EQ(task("gate"), TaskStatus::SUCCEEDED);
}

TEST_F(MissionTest, ABoardNobodyRecognizesIsNotRunInto) {
    // It is up to 0.7 m from where the map has it, and by then the gyro has turned the course a little.
    for (const char *words : {"layout=C seed=1", "layout=M1 seed=3", "layout=M4 seed=6", "layout=A seed=8"}) {
        Scenario scenario = scenario_of(std::string("moved=0.5 unseen=torpedo_board unseen=opening_ ") + words);
        scenario.errors.gyro_scale = 0.003;
        scenario.errors.gyro_drift = 0.0003;
        const Referee &flown = fly(scenario);
        SCOPED_TRACE(words + ("\n" + flown.report()));
        EXPECT_FALSE(course->hull.hits.contains("the board") || course->hull.hits.contains("the pinger's post"));
        EXPECT_GE(flown.points("gate"), 100.0);
    }
}

TEST_F(MissionTest, SurfacingIsTriedAgain) {
    Scenario scenario;
    bool pushed = false;
    scenario.meanwhile = [&](double) {
        Place &pose = course->hull.pose;
        if (status.task == "octagon" && pose.z > -0.45 && !std::exchange(pushed, true)) {
            pose.x += 0.75;  // between two of the pictures
            pose.y += 0.75;
        }
    };
    const Referee &flown = fly(scenario);
    EXPECT_TRUE(pushed);
    EXPECT_GE(flown.points("surface"), 800.0);
    EXPECT_GE(flown.points("home"), 300.0);
}

TEST_F(MissionTest, WhatIsLostFromSightAsItIsNeededIsLookedForAgain) {
    // The crates once it is down among them, and the board between the two torpedoes: which stands 1.8 m from where the
    // map has it.
    Scenario scenario = scenario_of("map=0 shift=torpedo_board:0:1.8");
    double crates_lost = NEVER, fired = NEVER;
    scenario.meanwhile = [&](const double t) {
        if (crates_lost == NEVER && status.task == "bins" && course->hull.pose.z < -1.0) {
            course->vision.forget("bin_");
            crates_lost = t;
        }
        fired = std::ranges::count(servos, "open torpedo_0") > 0 ? std::min(fired, t) : fired;
        course->vision.overlooked = {t >= crates_lost && t < crates_lost + 7.0 ? "bin_" : "-",
                                     t >= fired && t < fired + 6.0 ? "torpedo_board" : "-"};
    };
    const Referee &flown = fly(scenario);
    EXPECT_LT(crates_lost, NEVER);
    EXPECT_GE(flown.points("marker"), 1600.0);
    EXPECT_GE(flown.points("torpedo") + flown.points("sequence"), 2200.0);
}

TEST_F(MissionTest, CratesThatAreHardlyRecognizedAreLookedAtForLonger) {
    // One look in sixteen finds one, as by the networks of 2026, and the gate and the slalom were not even that. Alone,
    // it may be taken for its role's other one.
    double markers = 0.0;
    for (const char *words : {"layout=A seed=16", "layout=C seed=1", "layout=D seed=2", "layout=M1 seed=3 ",
                              "layout=M2 seed=4", "layout=M3 seed=5", "layout=M4 seed=6", "layout=semi_A seed=7"}) {
        Scenario scenario = scenario_of(
            std::string("recall=bin_:0.06 unseen=gate unseen=slalom_ unseen=path_ map=0 moved=0.7 passed=1 ") + words);
        scenario.mission = R"(<Sequence><Script code="@home_x := 3.0"/><SubTree ID="Bins"/></Sequence>)";
        scenario.misnamed = scenario.seed % 3 == 0;
        markers += fly(scenario).points("marker");
    }
    EXPECT_GE(markers / 8.0, 1100.0);
}

// --- The other missions

TEST_F(MissionTest, QualificationEndsAfloatPastTheGate) {
    EXPECT_GE(fly(scenario_of("mission=qualification")).points("gate"), 100.0);
    EXPECT_EQ(status.state, MissionStatus::SUCCEEDED);
    EXPECT_GT(course->hull.pose.x, 3.5);
    EXPECT_TRUE(lets_go()) << "no propeller turns while the divers come";
    for (int i = 0; i < 400; ++i) {
        course->step();
    }
    EXPECT_NEAR(course->hull.pose.z, Hull::AFLOAT, 0.01) << "until somebody fetches it";
}

TEST_F(MissionTest, PrequalificationRoundsTheMarker) {
    // Only a bar 1 m down, 3 m ahead of the start, and a marker 10 m past it. None of the course's props.
    Scenario scenario =
        scenario_of("mission=prequalification layout=M1 unseen=ALL map=-1 gate_x=3 gate_y=50 gate_yaw=0");
    scenario.heading_known = false;
    double around = 0.0, bearing = PI, closest = NEVER;
    int crossings = 0;
    bool past = false;
    scenario.meanwhile = [&](const double) {
        const Place &pose = course->hull.pose;
        const double now = std::atan2(pose.y, pose.x - 13.0);
        around += wrap(now - std::exchange(bearing, now));
        closest = std::min(closest, std::hypot(pose.x - 13.0, pose.y));
        if (past != (pose.x > 3.0)) {
            past = !past;
            ++crossings;
            EXPECT_LT(pose.z + Hull::TOP, -1.0) << "under the bar";
            EXPECT_LT(std::fabs(pose.y), 0.6);
        }
    };
    fly(scenario);
    EXPECT_EQ(status.state, MissionStatus::SUCCEEDED);
    EXPECT_EQ(crossings, 2);
    EXPECT_NEAR(std::fabs(around), 2.0 * PI, 0.5);
    EXPECT_GT(closest, 1.0);
    EXPECT_FALSE(course->referee.breached);
    EXPECT_TRUE(holds()) << "submerged, as a breach ends the run";
}
