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
        serve<MissionNode::LaunchTorpedo>("launch_torpedo", [this](const auto &request) {
            const bool jams = jammed.contains("torpedo_" + std::to_string(request.torpedo_id));
            if (request.open && !jams) {
                course->fire(request.torpedo_id);
            }
            return !jams;
        });
        serve<MissionNode::SetDropper>("set_dropper", [this](const auto &request) {
            const bool jams = jammed.contains("marker_" + std::to_string(request.dropper_id));
            if (request.open && !jams) {
                course->drop(request.dropper_id);
            }
            return !jams;
        });
        serve<MissionNode::SetGrabber>("set_grabber", [this](const auto &request) {
            course->grab(request.open);
            return true;
        });
        executor.add_node(drivers);
    }

    // As sub_low does it: the servo moves at once, and the answer comes when it has had its time. `move` says whether
    // it does.
    template <class Service, class Move>
    void serve(const std::string &name, const Move &move) {
        services.push_back(drivers->create_service<Service>(
            name, [this, move](const std::shared_ptr<rclcpp::Service<Service>> service,
                               const std::shared_ptr<rmw_request_id_t> header,
                               const std::shared_ptr<typename Service::Request> request) {
                typename Service::Response response;
                response.success = move(*request);
                answers.push_back({course->time + 1.0, [service, header, response]() mutable {
                                       service->send_response(*header, response);
                                   }});
            }));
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
        while (!(node->launch_torpedo->service_is_ready() && node->set_dropper->service_is_ready() &&
                 node->set_grabber->service_is_ready()) &&
               std::chrono::steady_clock::now() < deadline) {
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

    // Flies the mission to its end, or to the run's. Its process dies whenever `dies` says so.
    Course &fly(const Scenario &scenario, const std::function<bool()> &dies = [] { return false; }) {
        clock = std::make_unique<TestClock>();
        course = std::make_unique<Course>(scenario);
        answers.clear();
        launch();
        node->begin();
        while (course->time < scenario.run_time && node->step() && !course->breached) {
            tick();
            if (dies()) {
                relaunch();
            }
        }
        course->end();
        node->finish();
        executor.spin_some();  // the last servo was sent back, and nobody waited for that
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
    std::vector<const BT::TreeNode *> actuators;                   // in its tree
    std::set<std::string> jammed;                                  // what does not let go: torpedo_0, marker_1
    std::deque<std::pair<double, std::function<void()>>> answers;  // the drivers', and when, s of the run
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

TEST_F(CourseTest, FromAcrossThePoolAFewDegreesDoNotMissTheGate) {
    // Which at 18 m are up to 2.8 m, and the gate is 3 m wide. Nobody sees it, blank as it is from behind.
    for (const double off : {-9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0}) {
        Scenario scenario;
        scenario.layout = ACROSS.name;
        scenario.unseen = {"gate"};
        scenario.errors.bearing = off * M_PI / 180.0;
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::to_string(off) + " degrees\n" + flown.report());
        EXPECT_GE(flown.points("gate"), 100);
        // And it is not looked for in vain for long.
        EXPECT_LT(node->task("gate").duration, 225.0);
    }
}

TEST_F(CourseTest, BesideTheGateNothingCountsSoItGoesBack) {
    // 20 degrees off, it goes by beside it on every try. That shows once the slalom has been seen, or not before the
    // board.
    for (const std::set<std::string> &unseen : {std::set<std::string>{"gate"}, {"gate", "slalom_"}}) {
        Scenario scenario;
        scenario.layout = ACROSS.name;
        scenario.unseen = unseen;
        scenario.errors.bearing = 20.0 * M_PI / 180.0;
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::to_string(unseen.size()) + " unseen\n" + flown.report());
        EXPECT_GE(flown.points("gate"), 100);
        EXPECT_GE(flown.points("slalom_"), 1200);
        EXPECT_GE(flown.points("torpedo"), 2000);
        EXPECT_GE(flown.points("surface"), 800);
    }
}

TEST_F(CourseTest, AGateInDoubtIsLookedForAgain) {
    // The bearing is off by so many degrees, and nothing that would tell is seen, not even the board.
    for (const auto &[seed, off] : {std::pair{4U, 20.2}, {27U, -22.1}, {30U, 21.9}, {1035U, -22.6}, {1293U, 16.9}}) {
        Scenario scenario = pool(seed);
        scenario.recall.insert_or_assign("gate", 0.02);
        scenario.recall.insert_or_assign("panel", 0.0);
        scenario.left_role = scenario.swapped ? "SEARCH" : "SURVEY";
        scenario.errors.bearing = off * M_PI / 180.0;
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::to_string(seed) + "\n" + flown.report());
        EXPECT_GE(flown.points("gate"), 100);
        EXPECT_GE(flown.score(), 3000.0);
    }
}

TEST_F(CourseTest, AGateThatItGotStuckAtIsStillInDoubt) {
    // It hangs so low that the hull does not fit under its divider, and the bearing leads right there. The gate task
    // failed, nobody had noted a pass, and the vehicle went up in the octagon, which ended the run with nothing.
    for (const unsigned seed : {3045U, 3068U, 3134U}) {
        Scenario scenario = pool(seed);
        scenario.recall.insert_or_assign("gate", 0.02);
        scenario.recall.insert_or_assign("panel", 0.0);
        scenario.left_role = scenario.swapped ? "SEARCH" : "SURVEY";
        scenario.meanwhile = [this, low = false](const double) mutable {
            course->props.at("gate")[Z] -= std::exchange(low, true) ? 0.0 : 0.05;
        };
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::to_string(seed) + "\n" + flown.report());
        EXPECT_GE(flown.points("gate"), 100);
        EXPECT_GE(flown.score(), 3000.0);
    }
}

TEST_F(CourseTest, AGateInSightThatItWasKeptFromIsStillInDoubt) {
    // Caught in front of it for minutes. As it was in sight no pass was unseen, and the vehicle went up in the octagon.
    for (const double until : {180.0, 220.0, 260.0}) {
        Scenario scenario;
        scenario.layout = "M2";
        scenario.meanwhile = [&](const double t) { course->caught = t > 15.0 && t < until; };
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::to_string(until) + " s\n" + flown.report());
        EXPECT_GE(flown.points("gate"), 100);
        EXPECT_GE(flown.score(), 3000.0);
    }
}

TEST_F(CourseTest, KeptFromTheGateForTheWholeTaskItStillPassesItsOwnLane) {
    // It has read the panels, and passes once the slalom's task has begun. Nobody told it whose lane is whose, so it
    // took the left one there, and went on with its own role.
    for (const bool swapped : {false, true}) {
        Scenario scenario;
        scenario.layout = "M2";
        scenario.swapped = swapped;
        scenario.meanwhile = [&](const double t) { course->caught = t > 15.0 && t < 310.0; };
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::to_string(swapped) + "\n" + flown.report());
        ASSERT_EQ(task("gate"), TaskMsg::TIMED_OUT);
        EXPECT_POINTS(flown, "role", 150);
        EXPECT_POINTS(flown, "marker", 1600);
    }
}

TEST_F(CourseTest, ASlalomThatWasPutOffStaysPutOffAfterARestart) {
    // Nobody saw it, so it waits until the board has put the map right, and is flown at the end, from the gate. The
    // process dies after that, and the next one begins with the tree's first task: but beside the board.
    Scenario scenario;
    scenario.layout = ACROSS.name;
    scenario.unseen = {"gate", "slalom_", "path_"};
    scenario.map_error = 0.0;
    bool died = false;
    const Course &flown = fly(scenario, [&] {
        const bool now = !died && task("torpedoes") == TaskMsg::SUCCEEDED;
        died = died || now;
        return now;
    });
    SCOPED_TRACE(flown.report());
    ASSERT_TRUE(died);
    EXPECT_EQ(task("slalom"), TaskMsg::PENDING);
    EXPECT_NE(task("slalom_again"), TaskMsg::PENDING);
}

TEST_F(CourseTest, AGateSeenOnTheWayBackToItIsPassed) {
    // 27 degrees off it goes by beside it, and nothing that it sees tells. Only when it is back there to look once more
    // the gate is recognized, before it has gone through where else that might have been.
    Scenario scenario;
    scenario.layout = ACROSS.name;
    scenario.unseen = {"slalom_", "torpedo_board", "opening_", "path_"};
    scenario.errors.bearing = 27.0 * M_PI / 180.0;
    scenario.meanwhile = [this](double) {
        const bool back = task("gate_again") != TaskMsg::PENDING;
        course->overlooked = back ? std::set<std::string>{} : std::set<std::string>{"gate"};
    };
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_EQ(task("gate_again"), TaskMsg::SUCCEEDED);
    EXPECT_GE(flown.points("gate"), 100);
    EXPECT_GE(flown.points("surface"), 400);
}

TEST_F(CourseTest, TheGateIsFoundBetweenThePoolsWalls) {
    // From the far starts of A2, B2 and C2 in 2026, by networks that recognize little but the board. The vehicle ran
    // into a wall there, or into the gate's leg, took it for something else, and tried the same again.
    const std::vector<Wall> corner = {{1.065, 4.65}, {-0.506, 4.27}};
    const Place a2{17.4, 0.0, 0.513}, b2{21.9, 0.0, -0.154}, c2{17.8, 0.0, 0.06};
    for (const auto &[seed, gate, walls] : {std::tuple{52u, a2, corner},
                                            {148u, a2, corner},
                                            {101u, b2, corner},
                                            {51u, c2, {{0.0, 3.8}}},
                                            {115u, c2, {{0.0, 3.8}}},
                                            {139u, c2, {{0.0, 3.8}}}}) {
        Scenario scenario = pool(seed);
        scenario.layout = ACROSS.name;
        scenario.gate = gate;
        scenario.walls = walls;
        scenario.left_role = scenario.swapped ? "SEARCH" : "SURVEY";
        scenario.panels = false;
        for (const auto &[thing, chance] : {std::pair{"", 0.003}, {"gate", 0.003}, {"panel", 0.0}, {"bin_", 0.01}}) {
            scenario.recall[thing] = chance;
        }
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::to_string(seed) + "\n" + flown.report());
        EXPECT_GE(flown.points("gate"), 100);
    }
}

TEST_F(CourseTest, TheLaneTakenTellsTheRole) {
    // Sent through the left lane, but the bearing typed in is 8 degrees off: it takes the other one, and with it the
    // other role. Nobody sees the gate. What does is the slalom, or else the board.
    for (const std::set<std::string> &unseen : {std::set<std::string>{"gate"}, {"gate", "slalom_"}}) {
        Scenario scenario;
        scenario.layout = "M2";
        scenario.left_role = scenario.role = "SURVEY";
        scenario.unseen = unseen;
        scenario.map_error = 0.0;
        scenario.drift = 0.0;
        scenario.errors.bearing = -8.0 * M_PI / 180.0;
        scenario.meanwhile = [&](double) { course->blind = course->role_taken.empty(); };
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::to_string(unseen.size()) + " unseen\n" + flown.report());
        EXPECT_EQ(flown.role_taken, "SEARCH");
        EXPECT_EQ(node->tree->rootBlackboard()->get<std::string>("role"), "SEARCH");
        EXPECT_EQ(node->tree->rootBlackboard()->get<double>("side"), -1.0);
        EXPECT_GE(flown.points("marker"), 1600);
        EXPECT_GE(flown.points("torpedo") + flown.points("sequence"), 2200);
        EXPECT_GE(flown.points("slalom_"), 1800);
    }
}

TEST_F(CourseTest, WhatNobodySeesWaitsForTheBoard) {
    // As with the networks of 2026: they recognize neither the gate nor the poles or the crates, and all the map is off
    // by is the bearing that the crew typed in, until the board is seen.
    for (const auto &[layout, off] : {std::pair{"M2", 8.0}, {"D", -8.0}, {"M3", 7.0}, {"semi_A", -7.0}}) {
        Scenario scenario;
        scenario.layout = layout;
        scenario.unseen = {"gate", "slalom_", "bin_", "path_"};
        scenario.map_error = 0.0;
        scenario.drift = 0.0;
        scenario.errors.bearing = off * M_PI / 180.0;
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::string(layout) + "\n" + flown.report());
        EXPECT_GE(flown.points("torpedo"), 2000);
        // They would have fallen, and the rows been passed, 1 to 2 m off.
        EXPECT_LT(flown.awards.at("torpedo 1").time, flown.awards.at("marker 0").time);
        EXPECT_GE(flown.points("slalom_"), 1200);
        EXPECT_GE(flown.points("surface"), 800);
    }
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

TEST_F(CourseTest, BlindItPassesTheGateAndTheRowsAndBetsNothingOnTheRest) {
    for (const Layout &layout : LAYOUTS) {
        Scenario scenario;
        scenario.layout = layout.name;
        scenario.unseen = {""};
        scenario.turned = M_PI;
        const Course &flown = fly(scenario);
        SCOPED_TRACE(layout.name + "\n" + flown.report());
        EXPECT_GE(flown.points("gate"), 100);
        // On the way home, after it has looked for the board in vain, and with the drift of all that way.
        EXPECT_GE(flown.points("slalom_"), 1000);
        // By the bearing and the map alone nobody knows where the octagon is to a few meters.
        EXPECT_EQ(flown.lost_in, "");
        // And whoever has not recognized a pole yet will not find the crates.
        EXPECT_LT(node->task("bins").duration, 100.0);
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
    // Where the octagon is, or 2 m beside it: a breach there costs nothing any more.
    for (const double aside : {0.0, 2.0}) {
        Scenario scenario;
        scenario.unseen = {"octagon", "image_", "table"};
        scenario.map_sigma = 1.2;
        scenario.meanwhile = [&, moved = false](double) mutable {
            for (auto &[name, prop] : course->props) {
                prop[Y] += !moved && (name == "octagon" || name.starts_with("image_")) ? aside : 0.0;
            }
            moved = true;
        };
        const Course &flown = fly(scenario);
        SCOPED_TRACE(flown.report());
        EXPECT_EQ(task("octagon"), TaskMsg::FAILED);
        EXPECT_GE(flown.points("home"), 300);
        // The breach ends the run in the middle of it.
        EXPECT_EQ(task("octagon_last"), aside > 0.0 ? TaskMsg::PENDING : TaskMsg::SUCCEEDED);
        EXPECT_EQ(flown.breached, aside > 0.0);
        EXPECT_EQ(flown.lost_in, "");
        EXPECT_EQ(flown.points("surface") >= 400, aside == 0.0);
        EXPECT_EQ(flown.points("time") > 200, flown.points("surface") >= 800);
    }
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

TEST_F(CourseTest, AGateFurtherAwayIsOursIfItIsSeen) {
    // Without a map, from a dock further back: sub_vision is only told how far away ours may be.
    for (const double away : {7.5, 11.0, 14.0}) {
        Scenario scenario;
        scenario.gate = {away, 0.5, 0.0};
        scenario.gate_range = 20.0;
        scenario.map_error = -1.0;
        const Course &flown = fly(scenario);
        SCOPED_TRACE(flown.report());
        EXPECT_EQ(task("pass_gate"), TaskMsg::SUCCEEDED) << away;
        EXPECT_EQ(task("look_for_gate"), TaskMsg::PENDING) << "not only after a pass where it is not";
        EXPECT_GE(flown.points("slalom_"), 1800) << away;
        EXPECT_TRUE(flown.hits.empty()) << away;
    }
}

TEST_F(CourseTest, AGateThatWasMissedIsPassedAfterAll) {
    // Nobody recognizes it at first, and it is not where the crew said: to the side of that, or much further on.
    for (const auto &[bearing, away] : {std::pair{0.55, 2.85}, {-0.7, 2.85}, {0.0, 9.0}}) {
        Scenario scenario;
        scenario.gate = {away, 0.0, 0.0};
        scenario.turned = M_PI;
        scenario.errors.bearing = bearing;
        scenario.map_error = -1.0;
        scenario.meanwhile = [this](const double t) {
            course->overlooked = t < 60.0 ? std::set<std::string>{"gate"} : std::set<std::string>{};
        };
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::to_string(bearing) + " rad off, " + std::to_string(away) + " m away\n" + flown.report());
        EXPECT_GE(flown.points("gate"), 100);
        EXPECT_GE(flown.points("slalom_"), 1800);
        EXPECT_GE(flown.points("home"), 300);
    }
}

TEST_F(CourseTest, AGateThatNobodyKnowsTheWayToIsFoundInMurkyWater) {
    // It is behind the vehicle, or to its right, and only recognized from 3.5 m.
    for (const double turned : {M_PI, -M_PI_2}) {
        Scenario scenario;
        scenario.mission = "gate";
        scenario.layout = "M4";
        scenario.turned = turned;
        scenario.heading_known = false;
        scenario.map_error = -1.0;
        scenario.clarity = 0.35;
        const Course &flown = fly(scenario);
        EXPECT_POINTS(flown, "gate", 100);
    }
}

TEST_F(CourseTest, ALegInTheWayIsPassedFurtherIn) {
    // Nobody ever sees the gate, and the bearing leads into one of its legs, on the side of whichever lane it means to
    // take.
    for (const std::string left_role : {"SURVEY", "SEARCH"}) {
        for (const double bearing : {0.2, 0.25, 0.3}) {
            Scenario scenario;
            scenario.mission = "gate";
            scenario.gate = {4.5, 0.0, 0.0};
            scenario.left_role = left_role;
            scenario.unseen = {"gate"};
            scenario.map_error = -1.0;
            scenario.errors.bearing = left_role == scenario.role ? bearing : -bearing;
            const Course &flown = fly(scenario);
            SCOPED_TRACE(left_role + " on the left, " + std::to_string(bearing) + " rad off\n" + flown.report());
            EXPECT_TRUE(flown.hits.contains("the gate's leg"));
            EXPECT_GE(flown.points("gate"), 100);
        }
    }
}

TEST_F(CourseTest, WhatTheCrewSaysOfTheGateIsAsGoodAsReadingIt) {
    // Its panels cannot be read, or nobody sees it at all.
    for (const std::set<std::string> &unseen : {std::set<std::string>{}, {"gate"}}) {
        for (const bool swapped : {false, true}) {
            Scenario scenario;
            scenario.mission = "gate";
            scenario.map_error = -1.0;
            scenario.panels = false;
            scenario.unseen = unseen;
            scenario.swapped = swapped;
            scenario.left_role = swapped ? "SEARCH" : "SURVEY";
            const Course &flown = fly(scenario);
            SCOPED_TRACE(scenario.left_role + " on the left\n" + flown.report());
            EXPECT_EQ(flown.role_taken, scenario.role);
        }
    }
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
    for (const Layout &layout : LAYOUTS) {
        Scenario scenario;
        scenario.layout = layout.name;
        scenario.map_error = -1.0;
        scenario.clarity = 0.5;
        scenario.next_octagon = true;
        const Course &flown = fly(scenario);
        SCOPED_TRACE(layout.name + "\n" + flown.report());
        EXPECT_EQ(flown.lost_in, "");
        EXPECT_GE(flown.points("surface"), 800);
        EXPECT_GE(flown.points("home"), 300);
    }
}

TEST_F(CourseTest, AnotherCoursesOctagonIsLeftAlone) {
    // With ours nowhere to be seen: it is not searched for all over again, and the run ends at home.
    Scenario scenario;
    scenario.layout = "M2";
    scenario.map_error = -1.0;
    scenario.unseen = {"octagon", "image_", "table"};
    scenario.next_octagon = true;
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_EQ(task("octagon"), TaskMsg::FAILED);
    EXPECT_EQ(task("octagon_again"), TaskMsg::PENDING);
    EXPECT_GE(flown.points("home"), 300);
    EXPECT_EQ(flown.lost_in, "");
    EXPECT_LT(into(flown.props.at("gate"), flown.pose)[X], 0.0);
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
    // Something is in the way there, so in the end it goes through on the left.
    scenario.meanwhile = [this](double) {
        const Pose gate = course->props.at("gate");
        if (into(gate, course->pose)[Y] < 0.0) {
            course->pose[X] = std::min(course->pose[X], gate[X] - 1.6);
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

TEST_F(CourseTest, ABoardNobodyRecognizesIsNotRunInto) {
    // It is a meter from where the map has it, and by then the gyro has turned the course a little.
    for (unsigned seed = 1; seed <= 24; ++seed) {
        Scenario scenario;
        scenario.layout = LAYOUTS[seed % LAYOUTS.size()].name;
        scenario.seed = seed;
        scenario.unseen = {"torpedo_board", "opening_"};
        scenario.moved = 0.5;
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

TEST_F(CourseTest, RowsNotFoundAtFirstArePassedOnTheWayHome) {
    Scenario scenario;
    scenario.map_error = -1.0;
    scenario.meanwhile = [this](const double t) {
        course->overlooked = t < 150.0 ? std::set<std::string>{"slalom_"} : std::set<std::string>{};
    };
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_EQ(task("slalom"), TaskMsg::FAILED);
    EXPECT_GE(flown.points("slalom_"), 1800);
    EXPECT_GE(flown.points("home"), 300);
    EXPECT_GE(flown.points("time"), 200);
}

TEST_F(CourseTest, ARowBesideItsPlaceIsPassedHalfAGapFurther) {
    // Nobody sees the rows, and they are to one side of where the map has them: at first a pole is in the way.
    for (const double aside : {-0.9, -0.6, 0.6, 0.9}) {
        Scenario scenario;
        scenario.mission = "slalom";
        scenario.layout = "M4";
        scenario.gate = {-1.5, 0.0, 0.0};  // passed already
        scenario.map_error = 0.0;
        scenario.unseen = {"slalom_", "path_"};
        scenario.meanwhile = [&](double) {
            if (std::exchange(course->role_taken, scenario.role).empty()) {
                for (const char *row : {"slalom_1", "slalom_2", "slalom_3"}) {
                    course->props.at(row)[Y] += aside;
                }
            }
        };
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::to_string(aside) + " m\n" + flown.report());
        EXPECT_EQ(task("slalom"), TaskMsg::SUCCEEDED);
        EXPECT_EQ(flown.passed.size(), 3u);
        EXPECT_EQ(flown.hits.size(), 1u);
    }
}

TEST_F(CourseTest, ARowFurtherOnIsNotLeftSidewaysTooSoon) {
    // Nobody sees them again: when the first is passed by the map, the hull is still between its poles.
    Scenario scenario;
    scenario.mission = "slalom";
    scenario.layout = "M4";
    scenario.gate = {-1.5, 0.0, 0.0};
    scenario.map_error = 0.0;
    scenario.unseen = {"slalom_", "path_"};
    scenario.meanwhile = [&](double) {
        if (std::exchange(course->role_taken, scenario.role).empty()) {
            for (const char *row : {"slalom_1", "slalom_2", "slalom_3"}) {
                course->props.at(row)[X] += 0.7;
            }
        }
    };
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_EQ(flown.passed.size(), 3u);
    EXPECT_EQ(flown.hits.size(), 1u);
    EXPECT_LT(flown.time, 90.0);
}

TEST_F(CourseTest, ARowNearerThanItsPlaceIsBackedAwayFrom) {
    // Nobody sees them, and there is a pole ahead before it has lined up: it must not try that from there again and
    // again.
    for (const double aside : {-0.8, 0.6}) {
        Scenario scenario;
        scenario.mission = "slalom";
        scenario.layout = "M4";
        scenario.gate = {-1.5, 0.0, 0.0};
        scenario.map_error = 0.0;
        scenario.unseen = {"slalom_", "path_"};
        scenario.meanwhile = [&](double) {
            if (std::exchange(course->role_taken, scenario.role).empty()) {
                for (const char *row : {"slalom_1", "slalom_2", "slalom_3"}) {
                    course->props.at(row)[X] -= 0.8;
                    course->props.at(row)[Y] += aside;
                }
            }
        };
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::to_string(aside) + " m\n" + flown.report());
        EXPECT_EQ(flown.passed.size(), 3u);
        EXPECT_EQ(flown.hits.size(), 1u);
        EXPECT_LT(flown.touched.at("slalom_1"), 10.0);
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

TEST_F(CourseTest, WhatDoesNotLetGoCostsNothingElse) {
    for (const std::string stuck : {"torpedo_0", "torpedo_1", "marker_0", "marker_1"}) {
        jammed = {stuck};
        const Course &flown = fly(Scenario());
        SCOPED_TRACE(stuck + "\n" + flown.report());
        EXPECT_GE(flown.points("slalom_"), 1800);
        EXPECT_GE(flown.points("marker") + flown.points("torpedo"), 1600);
        EXPECT_GE(flown.points("surface"), 800);
        EXPECT_GE(flown.points("home"), 300);
    }
}

TEST_F(CourseTest, APictureNobodyRecognizesIsNotTheOnlyOne) {
    // It faces the role's other one or, without looking for long, all in turn.
    for (const auto &[unseen, longest] :
         {std::pair{"image_SURVEY_1", 90.0}, {"image_SURVEY_", 120.0}, {"image_", 120.0}}) {
        Scenario scenario;
        scenario.unseen = {unseen};
        const Course &flown = fly(scenario);
        EXPECT_POINTS(flown, "image", 400);
        EXPECT_POINTS(flown, "home", 300);
        EXPECT_LT(node->task("octagon").duration, longest) << unseen;
    }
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

TEST_F(CourseTest, CratesThatAreHardlyRecognizedAreLookedAtForLonger) {
    // One look in sixteen finds one, as by the networks of 2026, and the gate and the slalom were not even that. Alone,
    // it is taken for its role's other one in every third flight.
    double markers = 0.0;
    for (unsigned seed = 1; seed <= 24; ++seed) {
        Scenario scenario;
        scenario.mission = R"(<Sequence><Script code="@home_x := 3.0"/><SubTree ID="Bins"/></Sequence>)";
        scenario.layout = LAYOUTS[seed % LAYOUTS.size()].name;
        scenario.seed = seed;
        scenario.recall = {{"bin_", 0.06}};
        scenario.unseen = {"gate", "slalom_", "path_"};
        scenario.map_error = 0.0;  // the map has them right to each other, but not where they are
        scenario.moved = 0.7;
        scenario.misnamed = seed % 3 == 0;
        scenario.meanwhile = [&](double) { course->role_taken = scenario.role; };
        markers += fly(scenario).points("marker");
    }
    EXPECT_GE(markers / 24.0, 1150.0);
}

TEST_F(CourseTest, ACrateRecognizedForAMomentGetsAMarker) {
    // By networks that had nothing else before, nor have it again. The map is no help.
    Scenario scenario;
    scenario.mission = R"(<Sequence><Script code="@home_x := 3.0"/><SubTree ID="Bins"/></Sequence>)";
    scenario.map_error = 0.5;
    scenario.unseen = {"gate", "slalom_", "path_"};
    scenario.meanwhile = [&](double) {
        course->role_taken = scenario.role;
        course->overlooked = running("DropInto") ? std::set<std::string>{"bin_"} : course->overlooked;
    };
    EXPECT_POINTS(fly(scenario), "marker", 800);
}

TEST_F(CourseTest, ACrateNobodySeesIsKnownByItsNeighbours) {
    // They hang on one frame, which is half a meter from where the map has it.
    for (const std::string overlooked : {"bin_SURVEY_1", "bin_SURVEY_2", "bin_SURVEY_"}) {
        for (unsigned seed = 1; seed <= 4; ++seed) {
            Scenario scenario;
            scenario.seed = seed;
            scenario.layout = LAYOUTS[seed % LAYOUTS.size()].name;
            scenario.map_error = 0.0;
            scenario.moved = 0.5;
            scenario.unseen = {overlooked};
            const Course &flown = fly(scenario);
            SCOPED_TRACE(overlooked + ", seed " + std::to_string(seed) + '\n' + flown.report());
            EXPECT_POINTS(flown, "marker", 1600);
        }
    }
}

TEST_F(CourseTest, TheBoardIsFoundFarToOneSide) {
    // As the map is turned about the start by more than it admits to, in water in which it is seen from 3.2 m.
    for (const double aside : {-2.8, 2.8}) {
        Scenario scenario;
        scenario.map_error = 0.0;
        scenario.map_sigma = 1.5;
        scenario.clarity = 0.46;
        scenario.meanwhile = [&, moved = false](double) mutable {
            for (auto &[name, prop] : course->props) {
                const bool on_it = name == "torpedo_board" || name.starts_with("opening_");
                prop[Y] += on_it && !moved ? aside : 0.0;
            }
            moved = true;
        };
        const Course &flown = fly(scenario);
        SCOPED_TRACE(std::to_string(aside) + " m\n" + flown.report());
        EXPECT_GE(flown.points("torpedo"), 2000);
    }
}

TEST_F(CourseTest, TheSecondTorpedoWaitsUntilTheBoardIsInSight) {
    // Which stands 1.8 m from where the map has it, and is lost for a while between the shots.
    Scenario scenario;
    scenario.map_error = 0.0;
    scenario.meanwhile = [&, moved = false, fired = 1e9](const double t) mutable {
        for (auto &[name, prop] : course->props) {
            const bool on_it = name == "torpedo_board" || name.starts_with("opening_");
            prop[Y] += on_it && !moved ? 1.8 : 0.0;
        }
        moved = true;
        fired = node->progress.spent.contains("torpedo_0") ? std::min(fired, t) : fired;
        course->overlooked =
            t > fired && t < fired + 6.0 ? std::set<std::string>{"torpedo_board", "opening_"} : std::set<std::string>{};
    };
    const Course &flown = fly(scenario);
    EXPECT_POINTS(flown, "torpedo", 2000);
    EXPECT_POINTS(flown, "sequence", 200);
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
    // Nobody knows what the jaws were left at, but after that they are not opened when they are open.
    EXPECT_LE(flown.opened_again, 1);
    EXPECT_LT(node->task("octagon").duration, 190.0);
}

TEST_F(CourseTest, OnAShortClockThereIsTimeForSomeOfThem) {
    Scenario scenario;
    scenario.capabilities = {"torpedoes", "droppers", "grabber"};
    scenario.run_time = 420.0;
    const Course &flown = fly(scenario);
    SCOPED_TRACE(flown.report());
    EXPECT_GE(flown.points("basket"), 1400);
    EXPECT_GE(flown.points("turns"), 1000);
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

TEST_F(CourseTest, HeldWithNoWayOutItNoticesSoonerThanItsTimeIsUp) {
    // In a square of the rows and the gate: the way is planned anew again and again, and leads nowhere.
    Scenario scenario;
    scenario.mission = R"(<Sequence><Wait msec="10000"/><Move x="10.0" y="0.0" around="true"/></Sequence>)";
    scenario.map_error = -1.0;
    scenario.meanwhile = [this](const double t) {
        double side = 0.0;
        for (const char *wall : {"slalom_1", "slalom_2", "slalom_3", "gate"}) {
            Pose &prop = course->props.at(wall);
            prop = outOf({4.0, 0.0, prop[Z], 0.0, 0.0, side}, {1.6, 0.0, 0.0, 0.0, 0.0, 0.0});
            side += M_PI_2;
        }
        course->pose = {4.0, 0.0, -1.0, 0.0, 0.0, std::min(t, 10.0)};
    };
    fly(scenario);
    EXPECT_EQ(node->state, StatusMsg::FAILED);
    EXPECT_LT(course->time, 45.0);
    EXPECT_EQ(node->bumps.size(), 1u);
}

TEST_F(CourseTest, HeldNearItsGoalItNoticesToo) {
    // Near enough to be there, if there were not the poles to go around.
    Scenario scenario;
    scenario.mission = R"(<Move x="6.0" y="0.0" around="true" tolerance="4.5"/>)";
    scenario.map_error = -1.0;
    scenario.meanwhile = [this, held = std::optional<Pose>()](double) mutable {
        course->props.at("slalom_1") = {5.0, 0.0, -1.2, 0.0, 0.0, 0.0};
        held = course->pose[X] > 2.5 ? std::optional(held.value_or(course->pose)) : std::nullopt;
        course->pose = held.value_or(course->pose);
    };
    fly(scenario);
    EXPECT_EQ(node->state, StatusMsg::FAILED);
    EXPECT_LT(course->time, 30.0);
}

TEST_F(CourseTest, ASpiralLeavesOutWhatIsInItsWay) {
    // The poles are 2 m ahead: known, or found by running into them.
    for (const bool known : {true, false}) {
        Scenario scenario;
        scenario.mission = R"(<Sequence><Wait msec="3000"/><Spiral spacing="0.7" timeout_msec="60000"/></Sequence>)";
        scenario.map_error = -1.0;
        scenario.unseen = known ? std::set<std::string>{} : std::set<std::string>{"slalom_"};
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

TEST_F(CourseTest, WhatItLiesOnIsLeftUpwards) {
    // Something under it that it does not slide over as long as it presses down on it.
    Scenario scenario;
    scenario.mission = R"(<Sequence><Move z="-0.9"/><SubTree ID="GoTo" prop="gate" x="-1.5" y="0.0"/></Sequence>)";
    scenario.meanwhile = [this, held = std::optional<Pose>()](double) mutable {
        const bool lies = course->pose[Z] < -0.7 && course->pose[X] < 0.5;
        held = lies ? std::optional(held.value_or(course->pose)) : std::nullopt;
        course->pose = held.value_or(course->pose);
    };
    fly(scenario);
    EXPECT_EQ(node->state, StatusMsg::SUCCEEDED);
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
