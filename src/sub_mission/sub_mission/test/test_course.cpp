// Flies whole missions over a simulated course (course.hpp), with props missing, seen late, seen wrong or only mapped,
// and checks what they score. MISSION_LOG=1 shows what the mission does. The quick missions, by which a change of the
// trees is judged: FLIGHTS=<file, a scenario in each line> OUT=<file> test_course --gtest_filter=*QuickMissions

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <format>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "course.hpp"

using namespace std::chrono_literals;
using StatusMsg = MissionNode::StatusMsg;
using TaskMsg = MissionNode::TaskMsg;

namespace {

const auto *const ros_environment = ::testing::AddGlobalTestEnvironment(new RosEnvironment);

class CourseTest : public ::testing::Test {
   protected:
    void SetUp() override { executor.add_node(drivers.node); }

    // A mission process, as far as there is one here.
    void launch() {
        const Scenario &scenario = course->scenario;
        node = std::make_shared<MissionNode>();
        if (std::getenv("MISSION_LOG") == nullptr) {
            node->get_logger().set_level(rclcpp::Logger::Level::Fatal);
        }
        MissionClock::follow(clock->shared(), true);
        addTools(*node);
        node->parameters.role = scenario.role;
        node->parameters.left_role = scenario.left_role;
        node->parameters.capabilities = scenario.capabilities;
        node->parameters.obstacles = OBSTACLES;
        node->parameters.run_time = scenario.run_time;
        if (scenario.heading_known) {
            node->parameters.start_heading = course->bearing;
        }
        node->checkpoint = scratch("course.json");

        BT::BehaviorTreeFactory factory;
        node->registerNodes(factory);
        registerTrees(factory);
        auto blackboard = BT::Blackboard::create();
        node->initBlackboard(*blackboard);
        if (scenario.mission.starts_with('<')) {
            factory.registerBehaviorTreeFromText(R"(<root BTCPP_format="4"><BehaviorTree ID="Alone">)" +
                                                 scenario.mission + "</BehaviorTree></root>");
            node->tree = factory.createTree("Alone", std::move(blackboard));
        } else {
            node->tree =
                factory.createTreeFromFile(RESOURCES / "missions" / (scenario.mission + ".xml"), std::move(blackboard));
        }
        actuators.clear();
        for (const auto &subtree : node->tree->subtrees) {
            for (const auto &part : subtree->nodes) {
                const std::string &id = part->registrationName();
                if (id == "FireTorpedo" || id == "DropMarker" || id == "Grabber") {
                    actuators.push_back(part.get());
                }
            }
        }
        node->killed = false;
        node->armed = true;
        executor.add_node(node);
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (!Drivers::known(*node) && std::chrono::steady_clock::now() < deadline) {
            executor.spin_some();
            std::this_thread::sleep_for(1ms);
        }
        course->connect(*node);
    }

    void tick() {
        for (; !answers.empty() && answers.front().first <= course->time; answers.pop_front()) {
            answers.front().second();
        }
        // Requests and answers are on their way in wall time, while the course's stands still.
        if (std::ranges::any_of(actuators,
                                [](const auto *part) { return part->status() == BT::NodeStatus::RUNNING; })) {
            executor.spin_some();
        }
        clock->advance(50ms);
        course->step();
    }

    // The mission process has died, and another takes up its run.
    void relaunch() {
        node->report();  // as every second
        executor.remove_node(node);
        node->tree->haltTree();  // the vehicle holds, as after any mission that dies
        node.reset();
        for (int i = 0; i < 60; ++i) {
            clock->advance(50ms);
        }
        launch();
        ASSERT_TRUE(node->restore());
        node->progress.started = node->now().nanoseconds() - static_cast<std::int64_t>(course->time * 1e9);
        node->begin();
        for (int i = 0; i < 20; ++i) {
            tick();  // for the props
        }
    }

    // Flies the mission to its end, or to the run's. Its process dies whenever `dies` says so, and at `crashes`.
    Course &fly(const Scenario &scenario, const std::function<bool()> &dies = [] { return false; }) {
        clock = std::make_unique<TestClock>();
        course = std::make_unique<Course>(scenario);
        answers.clear();
        launch();
        node->begin();
        while (course->time < scenario.run_time && node->step() && !course->breached) {
            tick();
            const bool crash = !crashes.empty() && course->time > crashes.front();
            if (crash) {
                crashes.pop_front();
            }
            if (crash || dies()) {
                relaunch();
            }
        }
        course->end();
        node->finish();
        executor.spin_some();  // the last servo was sent back, and nobody waited for that
        executor.remove_node(node);
        return *course;
    }

    // A scenario in words, each key=value: degrees where Scenario has radians.
    Scenario scenario(const std::string &words) {
        static const std::map<std::string, std::string Scenario::*> texts = {{"layout", &Scenario::layout},
                                                                             {"mission", &Scenario::mission},
                                                                             {"role", &Scenario::role},
                                                                             {"left_role", &Scenario::left_role}};
        static const std::map<std::string, double Scenario::*> numbers = {
            {"clarity", &Scenario::clarity},   {"drift", &Scenario::drift},     {"gate_range", &Scenario::gate_range},
            {"map", &Scenario::map_error},     {"moved", &Scenario::moved},     {"moved_yaw", &Scenario::moved_yaw},
            {"run_time", &Scenario::run_time}, {"sigma", &Scenario::map_sigma}, {"speed", &Scenario::speed},
            {"too_high", &Scenario::too_high}, {"turned", &Scenario::turned}};
        static const std::map<std::string, bool Scenario::*> flags = {{"board_read", &Scenario::board_read},
                                                                      {"known", &Scenario::heading_known},
                                                                      {"next_octagon", &Scenario::next_octagon},
                                                                      {"panels", &Scenario::panels},
                                                                      {"swapped", &Scenario::swapped}};
        constexpr double DEGREE = M_PI / 180.0;
        // The errors of a pool come first, wherever they are named.
        const std::size_t errors = words.find("pool=");
        Scenario s = errors == std::string::npos ? Scenario{} : pool(std::stoul(words.substr(errors + 5)));
        jammed.clear();
        crashes.clear();
        std::map<std::string, double> at = {{"dark_from", 1e9},   {"dark_to", 1e9},    {"dvl", 1.0},
                                            {"dvl_off", 5.0},     {"dvl_period", 1e9}, {"gate_x", UNSET},
                                            {"gate_y", UNSET},    {"gate_yaw", UNSET}, {"kill_vision", 1e9},
                                            {"pinger_from", 0.0}, {"pool", 0.0},       {"tag", 0.0}};
        std::map<std::string, double> late, gone;
        std::istringstream stream(words);
        for (std::string word; stream >> word;) {
            const std::string key = word.substr(0, word.find('=')), value = word.substr(word.find('=') + 1);
            const std::string what = value.substr(0, value.find(':')), prefix = what == "ALL" ? "" : what;
            const auto number = [](const std::string &text) { return std::stod(text.substr(text.find(':') + 1)); };
            if (texts.contains(key)) {
                s.*texts.at(key) = value == "truth" ? (s.swapped ? "SEARCH" : "SURVEY") : value;
            } else if (numbers.contains(key)) {
                s.*numbers.at(key) = number(value);
            } else if (flags.contains(key)) {
                s.*flags.at(key) = value == "1";
            } else if (key == "seed") {
                s.seed = std::stoul(value);
            } else if (key == "jitter") {
                s.moved = number(value);
                s.moved_yaw = 0.4 * s.moved;
            } else if (key == "unseen") {
                s.unseen.insert(prefix);
            } else if (key == "recall") {
                s.recall.insert_or_assign(prefix, number(value));
            } else if (key == "head_err") {
                s.errors.bearing = number(value) * DEGREE;
            } else if (key == "wall") {
                s.walls.push_back({std::stod(what) * DEGREE, number(value)});
            } else if (key == "fitted") {
                s.capabilities = value.empty() ? std::vector<std::string>{} : std::vector{value};
            } else if (key == "grabber") {
                s.capabilities.push_back("grabber");
            } else if (key == "pinger") {
                s.pinger = value;
            } else if (key == "fails") {
                jammed.insert(value);
            } else if (key == "crash") {
                crashes.push_back(number(value));
            } else if (key == "late" || key == "gone") {
                (key == "late" ? late : gone)[what] = number(value);
            } else if (at.contains(key)) {
                at[key] = number(value);
            } else {
                ADD_FAILURE() << "no scenario knows " << word;
            }
        }
        for (const char *key : {"gate_x", "gate_y", "gate_yaw"}) {
            if (const double given = at.at(key); std::isfinite(given)) {
                s.gate = s.gate.value_or(Course::find(s).gate);
                (std::string(key) == "gate_x"   ? s.gate->x
                 : std::string(key) == "gate_y" ? s.gate->y
                                                : s.gate->yaw) = given;
            }
        }
        s.meanwhile = [this, at, late, gone](const double t) {
            const bool away = at.at("dvl_period") < 1e9 && std::fmod(t, at.at("dvl_period")) < at.at("dvl_off");
            course->dvl = at.at("dvl") > 0.0 && !away;
            course->blind = t > at.at("kill_vision") || (t > at.at("dark_from") && t < at.at("dark_to"));
            course->deaf = t < at.at("pinger_from");
            course->overlooked.clear();
            for (const auto &[what, until] : late) {
                course->overlooked.insert(t < until ? what : "-");
            }
            for (const auto &[what, from] : gone) {
                course->overlooked.insert(t > from ? what : "-");
            }
        };
        return s;
    }

    std::uint8_t task(const std::string &name) const { return node->task(name).state; }

    bool running(const std::string &tree) const {
        return std::ranges::any_of(node->tree->subtrees, [&](const auto &subtree) {
            return subtree->tree_ID == tree && subtree->nodes.front()->status() == BT::NodeStatus::RUNNING;
        });
    }

    // As sub_low does it: the servo moves at once, and the answer comes when it has had its time.
    Drivers drivers{[this](const std::string &what, const bool open) {
                        const bool jams = jammed.contains(what);
                        if (what == "grabber") {
                            course->grab(open);
                        } else if (open && !jams) {
                            what.starts_with("torpedo") ? course->fire(what.back() - '0')
                                                        : course->drop(what.back() - '0');
                        }
                        return !jams;
                    },
                    [this](const std::function<void()> &answer) { answers.emplace_back(course->time + 1.0, answer); }};
    rclcpp::executors::SingleThreadedExecutor executor;
    std::unique_ptr<TestClock> clock;
    std::unique_ptr<Course> course;
    std::shared_ptr<MissionNode> node;
    std::vector<const BT::TreeNode *> actuators;                   // in its tree
    std::set<std::string> jammed;                                  // what does not let go: torpedo_0, marker_1
    std::deque<double> crashes;                                    // of the mission process, s of the run
    std::deque<std::pair<double, std::function<void()>>> answers;  // the drivers', and when, s of the run
};

TEST_F(CourseTest, QuickMissions) {
    if (std::getenv("FLIGHTS") == nullptr) {
        GTEST_SKIP();
    }
    std::ifstream flights(std::getenv("FLIGHTS"));
    std::ofstream out(std::getenv("OUT"));
    for (std::string line; std::getline(flights, line);) {
        const Course &flown = fly(scenario(line));
        out << line << " |";
        for (const auto &[key, award] : flown.awards) {
            out << ' ' << key << ':' << award.points;
        }
        out << " | total:" << flown.score() << " t:" << flown.time << " lost_in:" << flown.lost_in << std::endl;
    }
}

// What a scenario must be worth at least, by the prefixes of what is scored, in points. t: s at most. clean: it has run
// into nothing; safe: no breach has ended a task.
struct Flight {
    const char *name;
    // One in every line. The first line belongs to each of the others; layout=* is every layout in turn.
    const char *scenarios;
    const char *worth;
};

class Flown : public CourseTest, public ::testing::WithParamInterface<Flight> {
   protected:
    std::vector<std::string> scenarios() const {
        std::istringstream lines(GetParam().scenarios);
        std::string common;
        std::getline(lines, common);
        std::vector<std::string> all;
        for (std::string line; std::getline(lines, line);) {
            all.push_back(common + " " + line);
        }
        if (all.empty()) {
            all.push_back(common);
        }
        if (const auto star = common.find("layout=*"); star != std::string::npos) {
            all.clear();
            for (const Layout &layout : LAYOUTS) {
                all.push_back(std::string(common).replace(star, 8, "layout=" + layout.name));
            }
        }
        return all;
    }
};

TEST_P(Flown, IsWorthIt) {
    for (const std::string &words : scenarios()) {
        const Course &flown = fly(scenario(words));
        SCOPED_TRACE(words + "\n" + flown.report());
        std::istringstream worth(GetParam().worth);
        for (std::string word; worth >> word;) {
            const std::string what = word.substr(0, word.find(':'));
            const double least = word == what ? 0.0 : std::stod(word.substr(what.size() + 1));
            if (word == what) {
                EXPECT_TRUE(what == "clean" ? flown.hits.empty() : flown.lost_in.empty()) << word;
            } else if (what == "t") {
                EXPECT_LT(flown.time, least);
            } else {
                double points = 0.0;
                for (const auto &part : BT::splitString(what, '+')) {
                    points += flown.points(std::string(part));
                }
                EXPECT_GE(points, least) << word;
            }
        }
    }
}

const Flight FLIGHTS[] = {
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
     "gate:100 role:150 style:800 slalom_:1800 marker:1600 torpedo+sequence:2200 surface+image:1200 home:300 time:900 "
     "clean"},
    {"FromAcrossThePool", "layout=across", "gate:100 slalom_:1800 marker:1600 torpedo:2000 surface:800 home:300 clean"},
    // A few degrees at 18 m are up to 2.8 m, and the gate is 3 m wide. Nobody sees it, blank as it is from behind.
    {"AFewDegreesOffAcrossThePool", R"(layout=across unseen=gate
head_err=-9
head_err=-6
head_err=-3
head_err=0
head_err=3
head_err=6
head_err=9)",
     "gate:100 t:899"},
    // By beside the gate on every try. That shows once the slalom has been seen, or not before the board.
    {"BesideTheGateNothingCounts", R"(layout=across unseen=gate head_err=20
seed=1
unseen=slalom_)",
     "gate:100 slalom_:1200 torpedo:2000 surface:800"},
    // From the far starts of A2, B2 and C2 in 2026: it runs into a wall of the pool, or into the gate's leg.
    {"BetweenThePoolsWalls",
     R"(layout=across left_role=truth panels=0 recall=ALL:0.003 recall=gate:0.003 recall=panel:0 recall=bin_:0.01
pool=52 gate_x=17.4 gate_yaw=0.513 wall=61:4.65 wall=-29:4.27
pool=148 gate_x=17.4 gate_yaw=0.513 wall=61:4.65 wall=-29:4.27
pool=101 gate_x=21.9 gate_yaw=-0.154 wall=61:4.65 wall=-29:4.27
pool=51 gate_x=17.8 gate_yaw=0.06 wall=0:3.8
pool=115 gate_x=17.8 gate_yaw=0.06 wall=0:3.8
pool=139 gate_x=17.8 gate_yaw=0.06 wall=0:3.8)",
     "gate:100"},
    // As with the networks of 2026, that recognize little but the board: all else waits for it.
    {"WhatNobodySeesWaitsForTheBoard", R"(unseen=gate unseen=slalom_ unseen=bin_ unseen=path_ map=0 drift=0
layout=M2 head_err=8
layout=D head_err=-8
layout=M3 head_err=7
layout=semi_A head_err=-7)",
     "torpedo:2000 slalom_:1200 surface:800"},
    {"WithoutAMap", "layout=* map=-1 role=SEARCH", "gate:100 slalom_:1800 marker:1600 torpedo:2000 surface:800 clean"},
    {"MurkyWater", "layout=* map=-1 clarity=0.5", "gate:100 slalom_:1200 surface:800 home:300"},
    {"TheCoinFlip", R"(mission=gate
turned=1.5708
turned=-1.5708
turned=3.1416
turned=1.5708 known=0
turned=-1.5708 known=0
turned=3.1416 known=0)",
     "gate+control+coin:550 style:800 t:95"},
    {"Blind", "layout=* unseen=ALL turned=3.1416", "gate:100 slalom_:1000 safe"},
    {"BlindWithoutAMap", R"(mission=gate layout=M1 unseen=ALL map=-1 turned=-1.5708 gate_y=0.4
gate_x=3.3
gate_x=4.0
gate_x=4.9)",
     "gate:100"},
    {"AWrongMap", R"(map=2
layout=C
layout=M4 clarity=0.5
layout=semi_A clarity=0.5)",
     "marker:1100 torpedo:2000 surface:800"},
    {"AGateFurtherAway", R"(map=-1 gate_range=20 gate_y=0.5 gate_yaw=0
gate_x=7.5
gate_x=11
gate_x=14)",
     "slalom_:1800 clean"},
    // Not recognized at first, and to one side of where the crew said, or much further on.
    {"AGateThatWasMissed", R"(map=-1 turned=3.1416 late=gate:60 gate_y=0 gate_yaw=0
gate_x=2.85 head_err=31.5
gate_x=2.85 head_err=-40
gate_x=9)",
     "gate:100 slalom_:1800 home:300"},
    {"AGateThatNobodyKnowsTheWayTo", R"(mission=gate layout=M4 map=-1 known=0 clarity=0.35
turned=3.1416
turned=-1.5708)",
     "gate:100"},
    {"TheCrewsWordIsAsGoodAsReadingThePanels", R"(mission=gate map=-1 panels=0
swapped=0 left_role=truth
swapped=1 left_role=truth
swapped=0 left_role=truth unseen=gate
swapped=1 left_role=truth unseen=gate)",
     "role:150"},
    {"TheNextCoursesOctagonIsNotOurs", "layout=* map=-1 clarity=0.5 next_octagon=1", "surface:800 home:300 safe"},
    {"NorIsItWithOursNowhereToBeSeen", "layout=M2 map=-1 next_octagon=1 unseen=octagon unseen=image_ unseen=table",
     "home:300 safe"},
    // Its role's panel is on the other side: it goes on with the lane's, by which the wrong crates are the right ones.
    {"AGuessedLaneMakesTheRole", "panels=0 role=SEARCH", "slalom_:1800 marker:600"},
    {"WhatIsNotThere", R"(map=-1
unseen=slalom_
unseen=bin_
unseen=torpedo_board unseen=opening_
unseen=path_)",
     "gate:100 surface:400 home:300 t:899"},
    // No model finds anything while it passes the bins, or while it would shoot.
    {"WhatWasMissedGetsASecondChance", R"(map=-1
layout=semi_A dark_from=45 dark_to=150
layout=M2 dark_from=90 dark_to=220)",
     "torpedo:2000 surface:800 home:300"},
    {"RowsNotFoundAtFirst", "map=-1 late=slalom_:150", "slalom_:1800 home:300 time:200"},
    {"WithNothingToLetGo", "fitted=", "slalom_:1800 surface:800 home:300 t:200"},
    {"WhatDoesNotLetGo", R"(
fails=torpedo_0
fails=torpedo_1
fails=marker_0
fails=marker_1)",
     "slalom_:1800 marker+torpedo:1600 surface:800 home:300"},
    {"APictureNobodyRecognizes", R"(
unseen=image_SURVEY_1
unseen=image_)",
     "image:400 home:300"},
    {"ABoardThatCannotBeRead", R"(board_read=0
swapped=0
swapped=1)",
     "torpedo:2000"},
    // They hang on one frame, which is half a meter from where the map has it.
    {"ACrateNobodySeesIsKnownByItsNeighbours", R"(map=0 moved=0.5
layout=C unseen=bin_SURVEY_1 seed=1
layout=D unseen=bin_SURVEY_2 seed=2
layout=M1 unseen=bin_SURVEY_ seed=3
layout=M2 unseen=bin_SURVEY_ seed=4)",
     "marker:1600"},
    {"OnlyTheOtherRolesCrates", "map=-1 unseen=bin_SURVEY_", "marker:600"},
    {"TimeIsKeptForTheOctagon", "run_time=420 speed=0.3", "gate:100 surface:800 image:400"},
    {"ASlowVehicle", "layout=A speed=0.3", "gate:100 slalom_:1800 marker+torpedo:3000 surface:800 home:300"},
    {"ADvlThatComesAndGoes", "dvl_period=60", "slalom_:1200 surface:800"},
    {"WithoutADvl", "dvl=0", "gate:100 slalom_:1200 torpedo:600 surface:800"},
    {"VisionThatDies", "kill_vision=100", "gate:100 surface:400 t:899"},
    {"AMissionThatDiesCarriesOn", "crash=30 crash=130 crash=210",
     "gate:100 slalom_:1800 marker+torpedo:3000 surface:800 home:300"},
    {"AGrabber", "layout=M3 moved=0.25 seed=8 grabber=1", "basket:2800 shown:1600 turns:1000 image:700 home:300 t:480"},
    {"AGrabberOnAShortClock", "run_time=420 grabber=1", "basket:1400 turns:1000 home:300"},
    // It sits down on the table's frame, at whatever height it sees the objects.
    {"ObjectsThatSeemHigherOrLower", R"(grabber=1
too_high=-0.04
too_high=0.03)",
     "basket:2800"},
    // One is nowhere to be found: it looks over the table again and again, and leaves in the baskets what is there.
    {"AnObjectNobodySees", "grabber=1 unseen=object_SEARCH_2", "basket:2100 turns:1000"},
    {"BasketsNobodyCanTellApart", "grabber=1 unseen=basket_", "basket:2000 turns:1000"},
};

INSTANTIATE_TEST_SUITE_P(Course, Flown, ::testing::ValuesIn(FLIGHTS),
                         [](const auto &flight) { return std::string(flight.param.name); });

#define EXPECT_POINTS(course, prefix, expected) EXPECT_GE((course).points(prefix), expected) << (course).report()

TEST_F(CourseTest, KeptFromTheGateForTheWholeTaskItStillPassesItsOwnLane) {
    // It has read the panels, and passes once the slalom's task has begun.
    for (const bool swapped : {false, true}) {
        Scenario scenario;
        scenario.layout = "M2";
        scenario.swapped = swapped;
        scenario.meanwhile = [&](const double t) { course->caught = t > 15.0 && t < 310.0; };
        const Course &flown = fly(scenario);
        ASSERT_EQ(task("gate"), TaskMsg::TIMED_OUT);
        EXPECT_POINTS(flown, "role", 150);
        EXPECT_POINTS(flown, "marker", 1600);
    }
}

TEST_F(CourseTest, ASlalomThatWasPutOffStaysPutOffAfterARestart) {
    // Nobody saw it, so it waits until the board has put the map right. The process dies after that, and the next one
    // begins with the tree's first task: but beside the board.
    bool died = false;
    const Course &flown = fly(scenario("layout=across unseen=gate unseen=slalom_ unseen=path_ map=0"),
                              [&] { return task("torpedoes") == TaskMsg::SUCCEEDED && !std::exchange(died, true); });
    SCOPED_TRACE(flown.report());
    ASSERT_TRUE(died);
    EXPECT_EQ(task("slalom"), TaskMsg::PENDING);
    EXPECT_NE(task("slalom_again"), TaskMsg::PENDING);
}

TEST_F(CourseTest, TheLaneTakenTellsTheRole) {
    // Sent through the left lane, but the bearing typed in is 8 degrees off: it takes the other one, and with it the
    // other role. Nobody sees the gate. What tells is the slalom, or else the board.
    for (const std::string unseen : {"unseen=gate", "unseen=gate unseen=slalom_"}) {
        Scenario scenario = this->scenario("layout=M2 left_role=SURVEY map=0 drift=0 head_err=-8 " + unseen);
        scenario.meanwhile = [&](double) { course->blind = course->role_taken.empty(); };
        const Course &flown = fly(scenario);
        SCOPED_TRACE(flown.report());
        EXPECT_EQ(flown.role_taken, "SEARCH");
        EXPECT_EQ(node->tree->rootBlackboard()->get<std::string>("role"), "SEARCH");
        EXPECT_GE(flown.points("marker"), 1600);
        EXPECT_GE(flown.points("torpedo") + flown.points("sequence"), 2200);
        EXPECT_GE(flown.points("slalom_"), 1200);
    }
}

TEST_F(CourseTest, ARoughMapIsBetOnLast) {
    // Where the octagon is, or 2 m beside it: a breach there costs nothing any more.
    for (const double aside : {0.0, 2.0}) {
        Scenario scenario = this->scenario("sigma=1.2 unseen=octagon unseen=image_ unseen=table");
        scenario.meanwhile = [&](double) { course->shift({"octagon", "image_"}, 0.0, aside); };
        const Course &flown = fly(scenario);
        SCOPED_TRACE(flown.report());
        EXPECT_EQ(task("octagon"), TaskMsg::FAILED);
        EXPECT_GE(flown.points("home"), 300);
        EXPECT_EQ(flown.breached, aside > 0.0);
        EXPECT_EQ(flown.lost_in, "");
        EXPECT_EQ(flown.points("surface") >= 400, aside == 0.0);
    }
}

TEST_F(CourseTest, WithSomethingInTheWayOfOneLaneItTakesTheOther) {
    Scenario scenario = this->scenario("mission=gate role=SEARCH");  // on the right
    scenario.meanwhile = [this](double) {
        const Pose gate = course->props.at("gate");
        if (into(gate, course->pose)[Y] < 0.0) {
            course->pose[X] = std::min(course->pose[X], gate[X] - 1.6);
        }
    };
    const Course &flown = fly(scenario);
    EXPECT_EQ(flown.role_taken, "SURVEY") << flown.report();
    EXPECT_EQ(node->tree->rootBlackboard()->get<std::string>("role"), "SURVEY");
}

TEST_F(CourseTest, AStyleThatFailsCostsNothingElse) {
    Scenario scenario;
    scenario.mission = "gate";
    scenario.meanwhile = [this](double) {
        if (task("style") == TaskMsg::RUNNING) {
            course->pose[YAW] = 0.0;  // held by something
        }
    };
    const Course &flown = fly(scenario);
    EXPECT_POINTS(flown, "gate", 100);
    EXPECT_EQ(task("style"), TaskMsg::FAILED);
    EXPECT_EQ(task("gate"), TaskMsg::SUCCEEDED);
}

TEST_F(CourseTest, ABoardNobodyRecognizesIsNotRunInto) {
    // It is a meter from where the map has it, and by then the gyro has turned the course a little.
    for (unsigned seed = 1; seed <= 24; ++seed) {
        Scenario scenario = this->scenario("moved=0.5 unseen=torpedo_board unseen=opening_");
        scenario.layout = LAYOUTS[seed % LAYOUTS.size()].name;
        scenario.seed = seed;
        scenario.errors.gyro_scale = 0.003;
        scenario.errors.gyro_drift = 0.0003;
        const Course &flown = fly(scenario);
        SCOPED_TRACE(scenario.layout + ", seed " + std::to_string(seed) + "\n" + flown.report());
        EXPECT_FALSE(flown.hits.contains("the board") || flown.hits.contains("the pinger's post"));
        EXPECT_GE(flown.points("gate"), 100);
    }
}

TEST_F(CourseTest, WhatTurnsOutToBeNothingIsSearchedForAgain) {
    // In turn something on the way there, and something well off it.
    for (const std::string prop : {"slalom_3", "path_2", "bin_SURVEY_1", "torpedo_board", "octagon"}) {
        for (const Pose &where : {Pose{5.5, -1.5, -1.2, 0.0, 0.0, 0.0}, Pose{9.0, -5.0, -1.2, 0.0, 0.0, 1.0}}) {
            Scenario scenario;
            scenario.map_error = -1.0;
            scenario.ghosts = {{prop, where}};
            const Course &flown = fly(scenario);
            SCOPED_TRACE(prop + "\n" + flown.report());
            EXPECT_GE(flown.points("slalom_"), 1800);
            EXPECT_GE(flown.points("marker"), 1600);
            EXPECT_GE(flown.points("torpedo"), 2000);
            EXPECT_GE(flown.points("surface"), 800);
        }
    }
}

TEST_F(CourseTest, RowsThatNobodySeesArePassedWhereTheyStand) {
    // To one side of where the map has them, and at first a pole is in the way: half a gap further. Further on, the
    // hull is still between the first one's poles as it is passed by the map. Nearer, a pole is ahead before it has
    // lined up.
    for (const auto &[on, aside] :
         {std::pair{0.0, -0.9}, {0.0, -0.6}, {0.0, 0.6}, {0.0, 0.9}, {0.7, 0.0}, {-0.8, -0.8}, {-0.8, 0.6}}) {
        Scenario scenario = this->scenario("mission=slalom layout=M4 gate_x=-1.5 map=0 unseen=slalom_ unseen=path_");
        scenario.meanwhile = [&](double) {
            course->role_taken = scenario.role;  // it has passed the gate
            course->shift({"slalom_"}, on, aside);
        };
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::format("{} m on, {} m aside\n{}", on, aside, flown.report()));
        EXPECT_EQ(flown.passed.size(), 3u);
        EXPECT_EQ(flown.hits.size(), 1u);
        EXPECT_LT(flown.time, 90.0);
    }
}

TEST_F(CourseTest, SurfacingIsTriedAgain) {
    Scenario scenario;
    bool pushed = false;
    scenario.meanwhile = [&](double) {
        if (task("octagon") == TaskMsg::RUNNING && course->pose[Z] > -0.45 && !std::exchange(pushed, true)) {
            course->pose[X] += 0.75;  // between two of the pictures
            course->pose[Y] += 0.75;
        }
    };
    const Course &flown = fly(scenario);
    EXPECT_TRUE(pushed);
    EXPECT_POINTS(flown, "surface", 800);
    EXPECT_POINTS(flown, "home", 300);
}

TEST_F(CourseTest, CratesLostFromSightAreLookedForAgain) {
    Scenario scenario;
    scenario.map_error = 0.5;
    double lost = 1e9;
    scenario.meanwhile = [&](const double t) {
        if (lost > t && running("DropInto") && course->pose[Z] < -0.75) {
            course->forget("bin_");
            lost = t;
        }
        course->overlooked = {t >= lost && t < lost + 7.0 ? "bin_" : "-"};
    };
    const Course &flown = fly(scenario);
    EXPECT_LT(lost, 1e9);
    EXPECT_POINTS(flown, "marker", 1600);
}

TEST_F(CourseTest, CratesThatAreHardlyRecognizedAreLookedAtForLonger) {
    // One look in sixteen finds one, as by the networks of 2026, and the gate and the slalom were not even that. Alone,
    // it is taken for its role's other one in every third flight.
    double markers = 0.0;
    for (unsigned seed = 1; seed <= 24; ++seed) {
        Scenario scenario = this->scenario("recall=bin_:0.06 unseen=gate unseen=slalom_ unseen=path_ map=0 moved=0.7");
        scenario.mission = R"(<Sequence><Script code="@home_x := 3.0"/><SubTree ID="Bins"/></Sequence>)";
        scenario.layout = LAYOUTS[seed % LAYOUTS.size()].name;
        scenario.seed = seed;
        scenario.misnamed = seed % 3 == 0;
        scenario.meanwhile = [&](double) { course->role_taken = scenario.role; };
        markers += fly(scenario).points("marker");
    }
    EXPECT_GE(markers / 24.0, 1100.0);
}

TEST_F(CourseTest, ACrateRecognizedForAMomentGetsAMarker) {
    // By networks that had nothing else before, nor have it again. The map is no help.
    Scenario scenario = this->scenario("map=0.5 unseen=gate unseen=slalom_ unseen=path_");
    scenario.mission = R"(<Sequence><Script code="@home_x := 3.0"/><SubTree ID="Bins"/></Sequence>)";
    scenario.meanwhile = [&](double) {
        course->role_taken = scenario.role;
        course->overlooked = running("DropInto") ? std::set<std::string>{"bin_"} : course->overlooked;
    };
    EXPECT_POINTS(fly(scenario), "marker", 800);
}

TEST_F(CourseTest, TheBoardIsFoundFarToOneSide) {
    // As the map is turned about the start by more than it admits to, in water in which it is seen from 3.2 m.
    for (const double aside : {-2.8, 2.8}) {
        Scenario scenario = this->scenario("map=0 sigma=1.5 clarity=0.46");
        scenario.meanwhile = [&](double) { course->shift({"torpedo_board", "opening_"}, 0.0, aside); };
        EXPECT_POINTS(fly(scenario), "torpedo", 2000);
    }
}

TEST_F(CourseTest, TheSecondTorpedoWaitsUntilTheBoardIsInSight) {
    // Which stands 1.8 m from where the map has it, and is lost for a while between the shots.
    Scenario scenario = this->scenario("map=0");
    scenario.meanwhile = [&, fired = 1e9](const double t) mutable {
        course->shift({"torpedo_board", "opening_"}, 0.0, 1.8);
        fired = node->progress.spent.contains("torpedo_0") ? std::min(fired, t) : fired;
        course->overlooked = {t > fired && t < fired + 6.0 ? "torpedo_board" : "-"};
    };
    const Course &flown = fly(scenario);
    EXPECT_POINTS(flown, "torpedo", 2000);
    EXPECT_POINTS(flown, "sequence", 200);
}

TEST_F(CourseTest, ThePingerSaysWhichComesFirst) {
    for (const std::string first : {"octagon", "torpedo_board"}) {
        const Course &flown = fly(scenario("pinger=" + first));
        SCOPED_TRACE(flown.report());
        ASSERT_TRUE(flown.awards.contains("surface") && flown.awards.contains("torpedo 0"));
        EXPECT_EQ(flown.awards.at("surface").time < flown.awards.at("torpedo 0").time, first == "octagon");
        EXPECT_GE(flown.points("torpedo") + flown.points("surface"), 2800);
    }
}

TEST_F(CourseTest, AnObjectThatWasOnlyPushedIsTriedAgain) {
    Scenario scenario = this->scenario("grabber=1");
    bool pushed = false;
    scenario.meanwhile = [&](double) {
        const Pose grasp = outOf(course->pose, {-0.350735, -0.073819, -0.241335, 0.0, 0.0, 0.0});
        Pose &object = course->props.at("object_SURVEY_1");
        const bool down = std::hypot(object[X] - grasp[X], object[Y] - grasp[Y], object[Z] - grasp[Z]) < 0.03;
        if (down && !std::exchange(pushed, true)) {
            object[X] += 0.06;
        }
    };
    const Course &flown = fly(scenario);
    EXPECT_TRUE(pushed);
    EXPECT_POINTS(flown, "basket object_SURVEY_1", 700);
}

TEST_F(CourseTest, ADeathBetweenTwoObjectsKeepsTheirCount) {
    bool died = false;
    const Course &flown = fly(scenario("grabber=1"), [&] {
        return node->tree->rootBlackboard()->get<double>("objects") > 0.0 && !std::exchange(died, true);
    });
    EXPECT_TRUE(died);
    EXPECT_POINTS(flown, "basket", 2800);
    EXPECT_POINTS(flown, "turns", 1000);
}

TEST_F(CourseTest, AnObjectOutOfReachDoesNotKeepItFromTheOthers) {
    Scenario scenario = this->scenario("grabber=1");
    scenario.meanwhile = [this](double) {
        // Something keeps it from coming down on this one.
        const Pose grasp = outOf(course->pose, {-0.350735, -0.073819, 0.0, 0.0, 0.0, 0.0});
        const Pose object = into(course->props.at("object_SURVEY_2"), grasp);
        if (std::hypot(object[X], object[Y]) < 0.1) {
            course->pose[Z] = std::max(course->pose[Z], -0.95);
        }
    };
    const Course &flown = fly(scenario);
    EXPECT_FALSE(flown.awards.contains("basket object_SURVEY_2"));
    EXPECT_POINTS(flown, "basket object_SURVEY_1", 700);
    EXPECT_POINTS(flown, "basket object_SEARCH", 1400);
    EXPECT_POINTS(flown, "home", 300);
}

TEST_F(CourseTest, ASpiralLeavesOutWhatIsInItsWay) {
    // The poles are 2 m ahead: known, or found by running into them.
    for (const bool known : {true, false}) {
        Scenario scenario = this->scenario(known ? "map=-1" : "map=-1 unseen=slalom_");
        scenario.mission = R"(<Sequence><Wait msec="3000"/><Spiral spacing="0.7" timeout_msec="60000"/></Sequence>)";
        scenario.meanwhile = [this](double) {
            course->pose[Z] = -1.2;
            course->props.at("slalom_1") = {2.0, 0.0, -1.2, 0.0, 0.0, 0.0};
        };
        double left = 0.0, right = 0.0;
        fly(scenario, [&] {
            left = std::max(left, course->pose[Y]);
            right = std::min(right, course->pose[Y]);
            return false;
        });
        EXPECT_LT(course->touched["slalom_1"], known ? 0.1 : 20.0);
        EXPECT_GT(left, 1.3);
        EXPECT_LT(right, -1.3) << "it goes on to the sides";
    }
}

TEST_F(CourseTest, ASpinThatHardlyTurnsIsStuck) {
    Scenario scenario;
    scenario.mission = "<Spin/>";
    scenario.meanwhile = [this, before = 0.0](double) mutable {
        // As one that slides along something.
        const double turned = normalizeAngle(course->pose[YAW] - before);
        course->pose[YAW] = before += std::fabs(before) > 1.0 ? std::clamp(turned, -5e-4, 5e-4) : turned;
    };
    fly(scenario);
    EXPECT_EQ(node->state, StatusMsg::FAILED);
    EXPECT_LT(course->time, 15.0);
}

TEST_F(CourseTest, QualificationEndsAtTheSurface) {
    clock = std::make_unique<TestClock>();
    course = std::make_unique<Course>(scenario("mission=qualification"));
    launch();
    node->begin();
    while (course->time < 300.0 && node->step()) {
        tick();
    }
    node->finish();
    executor.remove_node(node);
    EXPECT_EQ(node->state, StatusMsg::SUCCEEDED);
    EXPECT_POINTS(*course, "gate", 100);
    EXPECT_TRUE(course->breached);
    EXPECT_GT(course->pose[X], 3.5);
    for (int i = 0; i < 400; ++i) {
        course->step();
    }
    EXPECT_NEAR(course->pose[Z], Course::AFLOAT, 0.01) << "until somebody fetches it";
}

TEST_F(CourseTest, PrequalificationRoundsTheMarker) {
    // Only a bar 1 m down, 3 m ahead of the start, and a marker 10 m past it. None of the course's props.
    Scenario scenario = this->scenario("mission=prequalification layout=M1 unseen=ALL map=-1");
    double around = 0.0, bearing = M_PI, closest = 100.0;
    int crossings = 0;
    bool past = false;
    scenario.meanwhile = [&](const double) {
        course->shift({""}, 0.0, 50.0);
        const Pose &pose = course->pose;
        const double now = std::atan2(pose[Y], pose[X] - 13.0);
        around += normalizeAngle(now - std::exchange(bearing, now));
        closest = std::min(closest, std::hypot(pose[X] - 13.0, pose[Y]));
        if (past != (pose[X] > 3.0)) {
            past = !past;
            ++crossings;
            EXPECT_LT(pose[Z] + Course::HULL_TOP, -1.0) << "under the bar";
            EXPECT_LT(std::fabs(pose[Y]), 0.6);
        }
    };
    fly(scenario);
    EXPECT_EQ(node->state, StatusMsg::SUCCEEDED);
    EXPECT_EQ(crossings, 2);
    EXPECT_NEAR(std::fabs(around), 2.0 * M_PI, 0.5);
    EXPECT_GT(closest, 1.0);
    EXPECT_FALSE(course->breached);
}

}  // namespace
