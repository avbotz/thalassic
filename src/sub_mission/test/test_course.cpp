// Flies whole missions over a simulated course (course.hpp), with props missing, seen late, seen wrong or only mapped,
// and checks what they score. MISSION_LOG=1 shows what the mission does.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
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
    void SetUp() override {
        drivers = rclcpp::Node::make_shared("drivers");
        services.push_back(drivers->create_service<MissionNode::LaunchTorpedo>(
            "launch_torpedo", [this](const std::shared_ptr<MissionNode::LaunchTorpedo::Request> request,
                                     const std::shared_ptr<MissionNode::LaunchTorpedo::Response> response) {
                if (request->open) {
                    course->fire(request->torpedo_id);
                }
                response->success = true;
            }));
        services.push_back(drivers->create_service<MissionNode::SetDropper>(
            "set_dropper", [this](const std::shared_ptr<MissionNode::SetDropper::Request> request,
                                  const std::shared_ptr<MissionNode::SetDropper::Response> response) {
                if (request->open) {
                    course->drop(request->dropper_id);
                }
                response->success = true;
            }));
        services.push_back(drivers->create_service<MissionNode::SetGrabber>(
            "set_grabber", [this](const std::shared_ptr<MissionNode::SetGrabber::Request> request,
                                  const std::shared_ptr<MissionNode::SetGrabber::Response> response) {
                course->grab(request->open);
                response->success = true;
            }));
        executor.add_node(drivers);
    }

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
        node->parameters.capabilities = scenario.capabilities;
        node->parameters.obstacles = OBSTACLES;
        node->parameters.run_time = scenario.run_time;
        if (scenario.heading_known) {
            node->parameters.start_heading = scenario.turned;
        }
        node->checkpoint = (std::filesystem::path(::testing::TempDir()) / "course.json").string();

        BT::BehaviorTreeFactory factory;
        node->registerNodes(factory);
        registerTrees(factory);
        auto blackboard = BT::Blackboard::create();
        node->initBlackboard(*blackboard);
        node->tree =
            factory.createTreeFromFile(RESOURCES / "missions" / (scenario.mission + ".xml"), std::move(blackboard));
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
        while (!(node->launch_torpedo->service_is_ready() && node->set_dropper->service_is_ready() &&
                 node->set_grabber->service_is_ready()) &&
               std::chrono::steady_clock::now() < deadline) {
            executor.spin_some();
            std::this_thread::sleep_for(1ms);
        }
        course->connect(*node);
    }

    void tick() {
        // The drivers answer in wall time.
        if (std::ranges::any_of(actuators,
                                [](const auto *part) { return part->status() == BT::NodeStatus::RUNNING; })) {
            executor.spin_some();
            std::this_thread::sleep_for(3ms);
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
        node->begin();
        for (int i = 0; i < 20; ++i) {
            tick();  // for the props
        }
    }

    // Flies the mission to its end, or to the run's. Its process dies whenever `dies` says so.
    Course &fly(const Scenario &scenario, const std::function<bool()> &dies = [] { return false; }) {
        clock = std::make_unique<TestClock>();
        course = std::make_unique<Course>(scenario);
        launch();
        node->begin();
        while (course->time < scenario.run_time && node->step() && !course->breached) {
            tick();
            if (dies()) {
                relaunch();
            }
        }
        node->finish();
        executor.remove_node(node);
        return *course;
    }

    std::uint8_t task(const std::string &name) const { return node->task(name).state; }

    bool running(const std::string &tree) const {
        return std::ranges::any_of(node->tree->subtrees, [&](const auto &subtree) {
            return subtree->tree_ID == tree && subtree->nodes.front()->status() == BT::NodeStatus::RUNNING;
        });
    }

    std::shared_ptr<rclcpp::Node> drivers;
    std::vector<rclcpp::ServiceBase::SharedPtr> services;
    rclcpp::executors::SingleThreadedExecutor executor;
    std::unique_ptr<TestClock> clock;
    std::unique_ptr<Course> course;
    std::shared_ptr<MissionNode> node;
    std::vector<const BT::TreeNode *> actuators;  // in its tree
};

#define EXPECT_POINTS(course, prefix, expected) EXPECT_GE((course).points(prefix), expected) << (course).report()

TEST_F(CourseTest, AnyCourseIsWorthEverythingWhenItCanBeSeen) {
    // In turn by either lane, and with either role on the left.
    unsigned i = 0;
    for (const Layout &layout : LAYOUTS) {
        Scenario scenario;
        scenario.layout = layout.name;
        scenario.role = i % 2 == 0 ? "SEARCH" : "SURVEY";
        scenario.swapped = i % 4 > 1;
        scenario.moved = 0.25;
        scenario.seed = ++i;
        const Course &flown = fly(scenario);
        SCOPED_TRACE(layout.name + "\n" + flown.report());
        EXPECT_EQ(flown.role_taken, scenario.role);
        EXPECT_GE(flown.points("gate") + flown.points("control"), 250);
        EXPECT_GE(flown.points("style"), 800);
        EXPECT_GE(flown.points("slalom_"), 1800);
        EXPECT_GE(flown.points("marker"), 1600);
        EXPECT_GE(flown.points("torpedo") + flown.points("sequence"), 2200);
        EXPECT_GE(flown.points("surface") + flown.points("image"), 1200);
        EXPECT_GE(flown.points("home"), 300);
        EXPECT_GE(flown.points("time"), 200);
        EXPECT_TRUE(flown.hits.empty());
        EXPECT_GT(flown.nearest_pole, 1.0);
        for (const char *again : {"bins_again", "torpedoes_again", "octagon_again"}) {
            EXPECT_EQ(task(again), TaskMsg::PENDING) << again << " for nothing";
        }
    }
}

TEST_F(CourseTest, AStartFromAcrossThePoolIsWorthAsMuch) {
    Scenario scenario;
    scenario.layout = ACROSS.name;
    const Course &flown = fly(scenario);
    EXPECT_POINTS(flown, "gate", 100);
    EXPECT_POINTS(flown, "slalom_", 1800);
    EXPECT_POINTS(flown, "marker", 1600);
    EXPECT_POINTS(flown, "torpedo", 2000);
    EXPECT_POINTS(flown, "surface", 800);
    EXPECT_POINTS(flown, "home", 300);
    EXPECT_TRUE(flown.hits.empty()) << flown.report();
}

TEST_F(CourseTest, WithoutAMapEverythingIsFound) {
    for (const Layout &layout : LAYOUTS) {
        Scenario scenario;
        scenario.layout = layout.name;
        scenario.role = "SEARCH";  // from the right lane most of the slaloms are harder to see
        scenario.map_error = -1.0;
        const Course &flown = fly(scenario);
        SCOPED_TRACE(layout.name + "\n" + flown.report());
        EXPECT_GE(flown.points("gate"), 100);
        EXPECT_GE(flown.points("slalom_"), 1800);
        EXPECT_GE(flown.points("marker"), 1600);
        EXPECT_GE(flown.points("torpedo"), 2000);
        EXPECT_GE(flown.points("surface"), 800);
        EXPECT_TRUE(flown.hits.empty());
        EXPECT_TRUE(flown.breached);  // at the end, on purpose
    }
}

TEST_F(CourseTest, MurkyWaterIsNoReasonToGiveUp) {
    // Without a map, and nothing recognized from further than half as far as usual.
    for (const Layout &layout : LAYOUTS) {
        Scenario scenario;
        scenario.layout = layout.name;
        scenario.map_error = -1.0;
        scenario.clarity = 0.5;
        const Course &flown = fly(scenario);
        SCOPED_TRACE(layout.name + "\n" + flown.report());
        EXPECT_GE(flown.points("gate"), 100);
        EXPECT_GE(flown.points("slalom_"), 1200);
        EXPECT_GE(flown.points("surface"), 800);
        EXPECT_GE(flown.points("home"), 300);
    }
}

TEST_F(CourseTest, TheCoinFlipCostsNothing) {
    for (const double turned : {M_PI_2, -M_PI_2, M_PI}) {
        for (const bool known : {true, false}) {
            Scenario scenario;
            scenario.mission = "gate";
            scenario.turned = turned;
            scenario.heading_known = known;
            const Course &flown = fly(scenario);
            SCOPED_TRACE(std::to_string(turned) + (known ? " known\n" : " unknown\n") + flown.report());
            EXPECT_GE(flown.points("gate") + flown.points("coin flip") + flown.points("control"), 550);
            EXPECT_GE(flown.points("style"), 800);
            EXPECT_LT(flown.time, known ? 80.0 : 95.0);
        }
    }
}

TEST_F(CourseTest, BlindItStillPassesTheGateAndWhatTheMapKnows) {
    for (const Layout &layout : LAYOUTS) {
        Scenario scenario;
        scenario.layout = layout.name;
        scenario.unseen = {""};
        scenario.turned = M_PI;
        const Course &flown = fly(scenario);
        SCOPED_TRACE(layout.name + "\n" + flown.report());
        EXPECT_GE(flown.points("gate"), 100);
        EXPECT_GE(flown.points("slalom_"), 1200);
        EXPECT_GE(flown.points("surface"), 400);
    }
}

TEST_F(CourseTest, AWrongMapIsNoWorseThanNone) {
    for (const auto &[layout, clarity] : {std::pair{"C", 1.0}, {"M4", 0.5}, {"semi_A", 0.5}}) {
        Scenario scenario;
        scenario.layout = layout;
        scenario.clarity = clarity;
        scenario.map_error = 2.0;
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::string(layout) + "\n" + flown.report());
        EXPECT_GE(flown.points("marker"), 1100);
        EXPECT_GE(flown.points("torpedo"), 2000);
        EXPECT_GE(flown.points("surface"), 800);
    }
}

TEST_F(CourseTest, ARoughMapIsBetOnLast) {
    Scenario scenario;
    scenario.unseen = {""};
    scenario.map_sigma = 1.2;
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_EQ(task("octagon"), TaskMsg::FAILED);
    EXPECT_EQ(task("octagon_again"), TaskMsg::SUCCEEDED);
    EXPECT_GE(flown.points("surface"), 400);
    EXPECT_GE(flown.points("home"), 300);
}

TEST_F(CourseTest, BlindAndWithoutAMapItGoesWhereTheGateShouldBe) {
    for (const double gate_x : {3.3, 4.0, 4.9}) {
        Scenario scenario;
        scenario.layout = "M1";
        scenario.mission = "gate";
        scenario.unseen = {""};
        scenario.map_error = -1.0;
        scenario.turned = -M_PI_2;
        clock = std::make_unique<TestClock>();
        course = std::make_unique<Course>(scenario);
        course->props["gate"][X] = gate_x;
        course->props["gate"][Y] = 0.4;
        launch();
        node->begin();
        while (course->time < 300.0 && node->step()) {
            tick();
        }
        node->finish();
        executor.remove_node(node);
        EXPECT_POINTS(*course, "gate", 100);
        EXPECT_FALSE(course->breached);
    }
}

TEST_F(CourseTest, AGateSeenLateIsPassedBySight) {
    Scenario scenario;
    scenario.layout = "M1";
    scenario.mission = "gate";
    scenario.map_error = -1.0;
    scenario.gate_range = 2.9;
    const Course &flown = fly(scenario);
    EXPECT_POINTS(flown, "gate", 100);
    EXPECT_POINTS(flown, "role", 150);
    EXPECT_TRUE(flown.hits.empty()) << flown.report();
}

TEST_F(CourseTest, TheNextCoursesGateIsNotOurs) {
    for (const double map_error : {0.25, -1.0}) {
        Scenario scenario;
        scenario.mission = "gate";
        scenario.next_gate = true;
        scenario.map_error = map_error;
        scenario.turned = M_PI_2;
        const Course &flown = fly(scenario);
        EXPECT_POINTS(flown, "gate", 100);
        EXPECT_LT(std::fabs(flown.pose[Y]), 2.0) << flown.report();
    }
}

TEST_F(CourseTest, TheNextCoursesOctagonIsNotOurs) {
    Scenario scenario;
    scenario.layout = "M2";
    scenario.map_error = -1.0;
    scenario.clarity = 0.5;
    scenario.next_octagon = true;
    const Course &flown = fly(scenario);
    EXPECT_POINTS(flown, "surface", 800);
    EXPECT_POINTS(flown, "home", 300);
}

TEST_F(CourseTest, AGuessedLaneMakesTheRole) {
    Scenario scenario;
    scenario.panels = false;
    scenario.role = "SEARCH";  // whose panel is on the right, but it is not read
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_EQ(flown.role_taken, "SURVEY");
    EXPECT_GE(flown.points("slalom_"), 1800);  // on the side it did pass
    EXPECT_GE(flown.points("marker"), 600);    // the wrong role's, not knowing better
}

TEST_F(CourseTest, ThePanelOverTheLanePassedMakesTheRole) {
    Scenario scenario;
    scenario.mission = "gate";
    scenario.role = "SEARCH";  // on the right
    // Something is in the way there, so it goes through as if it saw nothing, on the left.
    scenario.meanwhile = [this](double) {
        if (node->task("pass_gate").state == TaskMsg::RUNNING) {
            course->pose[X] = std::min(course->pose[X], course->props.at("gate")[X] - 1.6);
        }
    };
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_EQ(task("pass_gate"), TaskMsg::FAILED);
    EXPECT_EQ(flown.role_taken, "SURVEY");
    EXPECT_EQ(node->tree->rootBlackboard()->get<std::string>("role"), "SURVEY");
}

TEST_F(CourseTest, AStyleThatFailsCostsNothingElse) {
    Scenario scenario;
    scenario.mission = "gate";
    scenario.meanwhile = [this](const double t) {
        if (node->task("style").state == TaskMsg::RUNNING && t > 0.0) {
            course->pose[YAW] = 0.0;  // held by something
        }
    };
    const Course &flown = fly(scenario);
    EXPECT_POINTS(flown, "gate", 100);
    EXPECT_EQ(task("style"), TaskMsg::FAILED);
    EXPECT_EQ(task("gate"), TaskMsg::SUCCEEDED);
}

TEST_F(CourseTest, WhatIsNotThereDoesNotHoldUpTheRest) {
    for (const std::string missing : {"slalom_", "bin_", "torpedo_board", "path_"}) {
        Scenario scenario;
        scenario.unseen = {missing};
        scenario.map_error = -1.0;
        if (missing == "torpedo_board") {
            scenario.unseen.insert("opening_");
        }
        const Course &flown = fly(scenario);
        SCOPED_TRACE("no " + missing + "\n" + flown.report());
        EXPECT_GE(flown.points("gate"), 100);
        EXPECT_FALSE(flown.time > 899.0);
        EXPECT_GE(flown.points("surface"), 400);
        EXPECT_GE(flown.points("home"), 300);
    }
}

TEST_F(CourseTest, WhatTurnsOutToBeNothingIsSearchedForAgain) {
    // In turn something on the way there, and something well off it.
    const Pose near = {5.5, -1.5, -1.2, 0.0, 0.0, 0.0};
    const Pose far = {9.0, -5.0, -1.2, 0.0, 0.0, 1.0};
    for (const std::string prop : {"slalom_3", "path_2", "bin_SURVEY_1", "torpedo_board", "octagon"}) {
        for (const Pose &where : {near, far}) {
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

TEST_F(CourseTest, WhatWasMissedGetsASecondChance) {
    // No model finds anything while it passes the bins, or while it would shoot.
    for (const auto &[layout, from, to] : {std::tuple{"semi_A", 45.0, 150.0}, {"M2", 90.0, 220.0}}) {
        Scenario scenario;
        scenario.layout = layout;
        scenario.map_error = -1.0;
        scenario.meanwhile = [this, from = from, to = to](const double t) { course->blind = t > from && t < to; };
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::string(layout) + "\n" + flown.report());
        EXPECT_GE(flown.points("torpedo"), 2000);
        EXPECT_GE(flown.points("surface"), 800);
        EXPECT_GE(flown.points("home"), 300);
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

TEST_F(CourseTest, WithNothingToLetGoItDoesTheRest) {
    Scenario scenario;
    scenario.capabilities = {};
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_GE(flown.points("slalom_"), 1800);
    EXPECT_GE(flown.points("surface"), 800);
    EXPECT_GE(flown.points("home"), 300);
    EXPECT_LT(flown.time, 200.0);
}

TEST_F(CourseTest, ABoardThatCannotBeReadIsShotAtAnyway) {
    for (const bool swapped : {false, true}) {
        Scenario scenario;
        scenario.board_read = false;
        scenario.swapped = swapped;
        const Course &flown = fly(scenario);
        EXPECT_POINTS(flown, "torpedo", 2000);
    }
}

TEST_F(CourseTest, ACrateTakenForAnotherStillGetsItsMarker) {
    Scenario scenario;
    scenario.mistaken = "bin_SURVEY_2";
    const Course &flown = fly(scenario);
    EXPECT_POINTS(flown, "marker", 1600);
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
        course->overlooked = t < lost + 7.0 && t >= lost ? std::set<std::string>{"bin_"} : std::set<std::string>{};
    };
    const Course &flown = fly(scenario);
    EXPECT_LT(lost, 1e9);
    EXPECT_POINTS(flown, "marker", 1600);
}

TEST_F(CourseTest, OnlyTheOtherRolesCratesWillDo) {
    Scenario scenario;
    scenario.unseen = {"bin_SURVEY_"};
    scenario.map_error = -1.0;
    const Course &flown = fly(scenario);
    EXPECT_POINTS(flown, "marker", 600);
}

TEST_F(CourseTest, TimeIsKeptForTheOctagonAndTheWayHome) {
    Scenario scenario;
    scenario.run_time = 420.0;
    scenario.speed = 0.3;
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_GE(flown.points("gate"), 100);
    EXPECT_GE(flown.points("surface"), 800);
    EXPECT_GE(flown.points("image"), 400);
}

TEST_F(CourseTest, ASlowVehicleStillFinishes) {
    Scenario scenario;
    scenario.speed = 0.3;
    scenario.layout = "A";
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_GE(flown.score(), 7000);
    EXPECT_GE(flown.points("home"), 300);
}

TEST_F(CourseTest, ThePingerSaysWhichComesFirst) {
    for (const std::string first : {"octagon", "torpedo_board"}) {
        Scenario scenario;
        scenario.pinger = first;
        scenario.capabilities = {"torpedoes", "droppers", "hydrophones"};
        const Course &flown = fly(scenario);
        SCOPED_TRACE(flown.report());
        ASSERT_TRUE(flown.awards.contains("surface"));
        ASSERT_TRUE(flown.awards.contains("torpedo 0"));
        EXPECT_EQ(flown.awards.at("surface").time < flown.awards.at("torpedo 0").time, first == "octagon");
        EXPECT_GE(flown.points("torpedo") + flown.points("surface"), 2800);
        EXPECT_GE(flown.points("home"), 300);
    }
}

TEST_F(CourseTest, ThePingerAloneLeadsToTheOctagon) {
    Scenario scenario;
    scenario.pinger = "octagon";
    scenario.capabilities = {"hydrophones"};
    scenario.unseen = {"torpedo_board", "opening_", "bin_", "path_"};
    scenario.map_error = -1.0;
    const Course &flown = fly(scenario);
    EXPECT_POINTS(flown, "surface", 800);
    EXPECT_LT(flown.awards.at("surface").time, 150.0) << flown.report();
}

TEST_F(CourseTest, ADvlThatComesAndGoesDelaysIt) {
    Scenario scenario;
    scenario.meanwhile = [this](const double t) { course->dvl = std::fmod(t, 60.0) > 5.0; };
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_GE(flown.points("slalom_"), 1200);
    EXPECT_GE(flown.points("surface"), 800);
}

TEST_F(CourseTest, WithoutADvlItGoesByWhatItSees) {
    Scenario scenario;
    scenario.meanwhile = [this](double) { course->dvl = false; };
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_GE(flown.points("gate"), 100);
    EXPECT_GE(flown.points("slalom_"), 1200);
    EXPECT_GE(flown.points("torpedo"), 600);
    EXPECT_GE(flown.points("surface"), 800);
}

TEST_F(CourseTest, VisionThatDiesLeavesWhatItSaw) {
    Scenario scenario;
    scenario.meanwhile = [this](const double t) { course->blind = t > 100.0; };
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_GE(flown.points("gate"), 100);
    EXPECT_GE(flown.points("surface"), 400);
    EXPECT_FALSE(flown.time > 899.0);
}

TEST_F(CourseTest, AMissionThatDiesCarriesOn) {
    std::deque<double> deaths = {30.0, 130.0, 210.0};
    const Course &flown = fly(Scenario(), [&] {
        const bool now = !deaths.empty() && course->time > deaths.front();
        if (now) {
            deaths.pop_front();
        }
        return now;
    });
    SCOPED_TRACE(flown.report());
    EXPECT_TRUE(deaths.empty());
    EXPECT_GE(flown.score(), 7000);
    EXPECT_GE(flown.points("home"), 300);
}

TEST_F(CourseTest, AGrabberDeliversObjects) {
    Scenario scenario;
    scenario.capabilities = {"torpedoes", "droppers", "grabber"};
    scenario.layout = "M3";
    scenario.moved = 0.25;  // so the table is not quite where the map has it
    scenario.seed = 8;
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_GE(flown.points("basket"), 2800);
    EXPECT_GE(flown.points("surface with"), 1600);
    EXPECT_GE(flown.points("turns"), 1000);
    EXPECT_GE(flown.points("image"), 700);
    EXPECT_GE(flown.points("home"), 300);
}

TEST_F(CourseTest, ItSitsDownToGrabAtWhateverHeightItSeesTheObjects) {
    for (const double too_high : {-0.04, 0.0, 0.03}) {
        Scenario scenario;
        scenario.capabilities = {"torpedoes", "droppers", "grabber"};
        scenario.too_high = too_high;
        const Course &flown = fly(scenario);
        SCOPED_TRACE(flown.report());
        EXPECT_GE(flown.points("basket"), 2800) << too_high;
        EXPECT_FALSE(flown.hits.contains("the tabletop, with the jaws")) << too_high;
    }
}

TEST_F(CourseTest, ATableOverlookedAtFirstIsFound) {
    Scenario scenario;
    scenario.capabilities = {"torpedoes", "droppers", "grabber"};
    scenario.map_error = -1.0;
    double there = 1e9;
    scenario.meanwhile = [&](const double t) {
        there = running("Objects") ? std::min(there, t) : there;
        course->overlooked = t < there + 5.0 ? std::set<std::string>{"table"} : std::set<std::string>{};
    };
    const Course &flown = fly(scenario);
    EXPECT_EQ(task("octagon"), TaskMsg::SUCCEEDED);
    EXPECT_POINTS(flown, "basket", 2800);
}

TEST_F(CourseTest, AnObjectOverlookedAtFirstIsFetchedLater) {
    Scenario scenario;
    scenario.capabilities = {"torpedoes", "droppers", "grabber"};
    scenario.meanwhile = [&](double) {
        const bool first = course->points("basket") == 0.0;
        course->overlooked = first ? std::set<std::string>{"object_SURVEY_1"} : std::set<std::string>{};
    };
    const Course &flown = fly(scenario);
    EXPECT_POINTS(flown, "basket", 2800);
    EXPECT_POINTS(flown, "turns", 1000);
}

TEST_F(CourseTest, WhatIsInABasketIsLeftThere) {
    // One is nowhere to be found, so it looks over the table again and again.
    Scenario scenario;
    scenario.capabilities = {"torpedoes", "droppers", "grabber"};
    scenario.unseen = {"object_SEARCH_2"};
    const Course &flown = fly(scenario);
    EXPECT_POINTS(flown, "basket", 2100);
    EXPECT_POINTS(flown, "turns", 1000);
    EXPECT_EQ(flown.let_go, 3) << flown.report();
}

TEST_F(CourseTest, AnObjectThatWasOnlyPushedIsTriedAgain) {
    Scenario scenario;
    scenario.capabilities = {"torpedoes", "droppers", "grabber"};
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

TEST_F(CourseTest, EitherBasketWillDoIfNobodyCanTellThemApart) {
    Scenario scenario;
    scenario.capabilities = {"torpedoes", "droppers", "grabber"};
    scenario.unseen = {"basket_"};
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_GE(flown.points("basket"), 2000);
    EXPECT_GE(flown.points("turns"), 1000);
}

TEST_F(CourseTest, ADeathBetweenTwoObjectsKeepsTheirCount) {
    Scenario scenario;
    scenario.capabilities = {"torpedoes", "droppers", "grabber"};
    bool died = false;
    const Course &flown = fly(scenario, [&] {
        return node->tree->rootBlackboard()->get<double>("objects") > 0.0 && !std::exchange(died, true);
    });
    SCOPED_TRACE(flown.report());
    EXPECT_TRUE(died);
    EXPECT_GE(flown.points("basket"), 2800);
    EXPECT_GE(flown.points("turns"), 1000);
    EXPECT_GE(flown.points("image"), 700);
    EXPECT_GE(flown.points("home"), 300);
}

TEST_F(CourseTest, AnObjectOutOfReachDoesNotKeepItFromTheOthers) {
    Scenario scenario;
    scenario.capabilities = {"torpedoes", "droppers", "grabber"};
    scenario.meanwhile = [this](double) {
        // Something keeps it from coming down on this one.
        const Pose grasp = outOf(course->pose, {-0.350735, -0.073819, 0.0, 0.0, 0.0, 0.0});
        const Pose object = into(course->props.at("object_SURVEY_2"), grasp);
        if (std::hypot(object[X], object[Y]) < 0.1) {
            course->pose[Z] = std::max(course->pose[Z], -0.95);
        }
    };
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_FALSE(flown.awards.contains("basket object_SURVEY_2"));
    EXPECT_GE(flown.points("basket object_SURVEY_1"), 700);
    EXPECT_GE(flown.points("basket object_SEARCH"), 1400);
    EXPECT_GE(flown.points("home"), 300);
}

TEST_F(CourseTest, QualificationEndsAtTheSurface) {
    Scenario scenario;
    scenario.mission = "qualification";
    clock = std::make_unique<TestClock>();
    course = std::make_unique<Course>(scenario);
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
    Scenario scenario;
    scenario.mission = "prequalification";
    scenario.unseen = {""};
    scenario.map_error = -1.0;
    scenario.layout = "M1";
    clock = std::make_unique<TestClock>();
    course = std::make_unique<Course>(scenario);
    // Only a bar 1 m down, 3 m ahead of the start, and a marker 10 m past it. None of the course's props.
    for (auto &[name, prop] : course->props) {
        prop[Y] += 50.0;
    }
    launch();
    node->begin();
    double around = 0.0;
    double bearing = M_PI;
    int crossings = 0;
    bool past = false;
    double closest = 100.0;
    while (course->time < 600.0 && node->step()) {
        tick();
        const Pose &pose = course->pose;
        const double now = std::atan2(pose[Y], pose[X] - 13.0);
        around += normalizeAngle(now - bearing);
        bearing = now;
        closest = std::min(closest, std::hypot(pose[X] - 13.0, pose[Y]));
        if (past != (pose[X] > 3.0)) {
            past = !past;
            ++crossings;
            EXPECT_LT(pose[Z] + Course::HULL_TOP, -1.0) << "under the bar";
            EXPECT_LT(std::fabs(pose[Y]), 0.6);
        }
    }
    node->finish();
    executor.remove_node(node);
    EXPECT_EQ(node->state, StatusMsg::SUCCEEDED);
    EXPECT_EQ(crossings, 2);
    EXPECT_NEAR(std::fabs(around), 2.0 * M_PI, 0.5);
    EXPECT_GT(closest, 1.0);
    EXPECT_FALSE(course->breached);
}

}  // namespace
