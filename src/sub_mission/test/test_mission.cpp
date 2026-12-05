// Need no other ROS node: tests write MissionNode's state as its callbacks would and tick trees on this thread.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <typeinfo>
#include <utility>

#include "behaviortree_cpp/bt_factory.h"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "sub_mission/mission_node.hpp"

using namespace std::chrono_literals;
using SetpointMsg = Vehicle::SetpointMsg;

namespace {

class RosEnvironment : public ::testing::Environment {
   public:
    void SetUp() override { rclcpp::init(0, nullptr); }
    void TearDown() override { rclcpp::shutdown(); }
};

const auto *const ros_environment = ::testing::AddGlobalTestEnvironment(new RosEnvironment);

const std::filesystem::path RESOURCES = SUB_MISSION_RESOURCES;

std::string readFile(const std::filesystem::path &path) {
    std::stringstream text;
    text << std::ifstream(path).rdbuf();
    return text.str();
}

class MissionTest : public ::testing::Test {
   protected:
    void SetUp() override {
        node = std::make_shared<MissionNode>();
        node->killed = false;
        node->registerNodes(factory);
        // Every packaged tree and mission, as `mission` registers them.
        for (const char *directory : {"trees", "missions"}) {
            for (const auto &entry : std::filesystem::directory_iterator(RESOURCES / directory)) {
                factory.registerBehaviorTreeFromFile(entry.path());
            }
        }
    }

    BT::Tree tree(const std::string &body) {
        factory.registerBehaviorTreeFromText(R"(<root BTCPP_format="4"><BehaviorTree ID="Test">)" + body +
                                             "</BehaviorTree></root>");
        auto blackboard = BT::Blackboard::create();
        node->initBlackboard(*blackboard);
        return factory.createTree("Test", blackboard);
    }

    // sub_control reporting the last command taken up, with every axis on target.
    void arrive() {
        Vehicle::ErrorMsg error;
        error.command_id = vehicle().last_sent.id;
        vehicle().onError(error);
    }

    // Ticks until not RUNNING or `limit` passes, calling `step` after each tick.
    BT::NodeStatus run(BT::Tree &tree, const std::function<void()> &step, const std::chrono::milliseconds limit = 3s) {
        const auto deadline = std::chrono::steady_clock::now() + limit;
        BT::NodeStatus status = tree.tickOnce();
        while (status == BT::NodeStatus::RUNNING && std::chrono::steady_clock::now() < deadline) {
            step();
            std::this_thread::sleep_for(5ms);
            status = tree.tickOnce();
        }
        return status;
    }

    BT::NodeStatus arriving(BT::Tree &tree, const std::chrono::milliseconds limit = 3s) {
        return run(tree, [this] { arrive(); }, limit);
    }

    BT::NodeStatus stuck(BT::Tree &tree, const std::chrono::milliseconds limit = 3s) {
        return run(tree, [] {}, limit);
    }

    // Arrives at every target, and turns 0.2 rad per tick while given a yaw rate.
    BT::NodeStatus simulate(BT::Tree &tree, const std::chrono::milliseconds limit = 5s) {
        return run(
            tree,
            [this] {
                const SetpointMsg &sent = vehicle().last_sent;
                if (sent.mode[YAW] == SetpointMsg::VELOCITY) {
                    vehicle().pose[YAW] = normalizeAngle(vehicle().pose[YAW] + std::copysign(0.2, sent.velocity[YAW]));
                } else if (sent.mode[YAW] == SetpointMsg::POSITION) {
                    vehicle().pose[YAW] = sent.position[YAW];
                }
                arrive();
            },
            limit);
    }

    // sub_vision's track of a prop, as MissionNode's callback takes it.
    void see(const std::string &name, const double x, const double y, const double z, const double yaw,
             const unsigned times_seen = 10, const std::map<std::string, std::string> &labels = {}) {
        MissionNode::Prop prop;
        prop.name = name;
        prop.pose.pose.position.x = x;
        prop.pose.pose.position.y = y;
        prop.pose.pose.position.z = z;
        prop.pose.pose.orientation.z = std::sin(yaw / 2.0);
        prop.pose.pose.orientation.w = std::cos(yaw / 2.0);
        prop.times_seen = times_seen;
        for (const auto &[key, value] : labels) {
            prop.labels.emplace_back();
            prop.labels.back().key = key;
            prop.labels.back().value = value;
        }
        sub_vision_interfaces::msg::PropArray props;
        props.props.push_back(prop);
        node->props_callback(props);
    }

    Vehicle &vehicle() { return node->vehicle; }
    const SetpointMsg &sent() { return vehicle().last_sent; }

    std::shared_ptr<MissionNode> node;
    BT::BehaviorTreeFactory factory;
};

TEST_F(MissionTest, EveryPackagedMissionLoads) {
    std::size_t count = 0;
    for (const auto &entry : std::filesystem::directory_iterator(RESOURCES / "missions")) {
        try {
            const BT::Tree loaded = factory.createTreeFromFile(entry.path());
        } catch (const std::exception &error) {
            ADD_FAILURE() << entry.path().filename() << ": " << error.what();
        }
        ++count;
    }
    EXPECT_GT(count, 0u);
}

TEST_F(MissionTest, TreeIdsAreUnique) {
    // trees/ and missions/ share one factory, where a duplicate ID silently replaces the first.
    const std::string marker = R"(<BehaviorTree ID=")";
    std::map<std::string, std::string> files;
    for (const char *directory : {"trees", "missions"}) {
        for (const auto &entry : std::filesystem::directory_iterator(RESOURCES / directory)) {
            const std::string xml = readFile(entry.path());
            const std::string file = std::string(directory) + "/" + entry.path().filename().string();
            for (std::size_t at = xml.find(marker); at != std::string::npos; at = xml.find(marker, at + 1)) {
                const std::size_t begin = at + marker.size();
                const std::string id = xml.substr(begin, xml.find('"', begin) - begin);
                const auto [first, unique] = files.emplace(id, file);
                EXPECT_TRUE(unique) << id << " is defined in " << first->second << " and " << file;
            }
        }
    }
    EXPECT_GT(files.size(), 0u);
}

TEST_F(MissionTest, GrootProjectModelsEveryNode) {
    // Groot2 edits against Project.btproj's models, not the C++.
    const std::string project = readFile(RESOURCES / "Project.btproj");
    std::set<std::string> registered;
    for (const auto &[id, manifest] : factory.manifests()) {
        if (factory.builtinNodes().count(id) != 0 || manifest.type == BT::NodeType::SUBTREE) {
            continue;
        }
        registered.insert(id);
        const std::size_t begin = project.find("ID=\"" + id + "\"");
        ASSERT_NE(begin, std::string::npos) << id << " is not modelled";
        const std::string model = project.substr(begin, project.find("ID=", begin + 1) - begin);
        for (const auto &[port, info] : manifest.ports) {
            const std::string declared = "name=\"" + port + "\"";
            EXPECT_NE(model.find(declared), std::string::npos) << id << "." << port << " is not modelled";
            if (info.defaultValue().empty()) {
                continue;
            }
            const std::size_t at = model.find(declared);
            const std::string line = model.substr(at, model.find('>', at) - at);
            const std::size_t value = line.find("default=\"");
            ASSERT_NE(value, std::string::npos) << id << "." << port << " has no default in the model";
            const std::string modelled = line.substr(value + 9, line.find('"', value + 9) - value - 9);
            const std::string expected = info.defaultValueString();
            if (info.type() == typeid(double)) {
                const double a = std::stod(modelled);
                const double b = std::stod(expected);
                EXPECT_TRUE(a == b || (std::isnan(a) && std::isnan(b)) || std::fabs(a - b) < 1e-6)
                    << id << "." << port << " should default to " << expected;
            } else {
                EXPECT_EQ(modelled, expected) << id << "." << port;
            }
        }
    }
    for (std::size_t at = project.find("<Action ID=\""); at != std::string::npos;
         at = project.find("<Action ID=\"", at + 1)) {
        const std::size_t begin = at + 12;
        const std::string id = project.substr(begin, project.find('"', begin) - begin);
        EXPECT_EQ(registered.count(id), 1u) << id << " is modelled but not registered";
    }
}

TEST_F(MissionTest, NormalizeAngleWrapsAnyAngle) {
    EXPECT_DOUBLE_EQ(normalizeAngle(0.5), 0.5);
    EXPECT_NEAR(normalizeAngle(2.0 * M_PI + 0.5), 0.5, 1e-12);
    EXPECT_NEAR(normalizeAngle(-3.5 * M_PI), 0.5 * M_PI, 1e-12);
    EXPECT_TRUE(std::isnan(normalizeAngle(UNSET)));
}

TEST_F(MissionTest, VehicleCommandsOnlyTheAxesItNames) {
    vehicle().targets[X] = 1.0;
    vehicle().moveTo({UNSET, 2.0, -1.0, UNSET, UNSET, UNSET});
    EXPECT_EQ(sent().mode[X], SetpointMsg::POSITION);  // x and y share a mode
    EXPECT_DOUBLE_EQ(sent().position[X], 1.0);
    EXPECT_DOUBLE_EQ(sent().position[Y], 2.0);
    EXPECT_EQ(sent().mode[YAW], SetpointMsg::KEEP);

    vehicle().drive({UNSET, 0.5, UNSET, UNSET, UNSET, UNSET});
    EXPECT_EQ(sent().mode[X], SetpointMsg::VELOCITY);
    EXPECT_DOUBLE_EQ(sent().velocity[X], 0.0);
    EXPECT_EQ(sent().mode[Z], SetpointMsg::KEEP);
    EXPECT_DOUBLE_EQ(sent().timeout, Vehicle::STREAM_TIMEOUT);
    EXPECT_TRUE(std::isnan(vehicle().targets[X]));
    EXPECT_DOUBLE_EQ(vehicle().targets[Z], -1.0);
}

TEST_F(MissionTest, ProgressIgnoresErrorsAboutEarlierCommands) {
    const std::uint64_t first = vehicle().moveTo({UNSET, UNSET, -1.0, UNSET, UNSET, UNSET});
    arrive();
    const Axes z = {false, false, true, false, false, false};
    EXPECT_EQ(vehicle().progress(first, z), Vehicle::Progress::ARRIVED);
    const std::uint64_t second = vehicle().moveTo({UNSET, UNSET, -2.0, UNSET, UNSET, UNSET});
    EXPECT_EQ(vehicle().progress(second, z), Vehicle::Progress::MOVING);
    vehicle().error->command_id = second;
    vehicle().error->command_rejected = true;
    EXPECT_EQ(vehicle().progress(second, z), Vehicle::Progress::REJECTED);
}

TEST_F(MissionTest, OdometryIsTakenUnchanged) {
    nav_msgs::msg::Odometry odometry;
    odometry.pose.pose.position.y = 2.0;
    odometry.pose.pose.position.z = -3.0;
    odometry.pose.pose.orientation.w = std::cos(0.25);
    odometry.pose.pose.orientation.z = std::sin(0.25);  // yaw 0.5, a turn left
    vehicle().onOdometry(odometry);
    EXPECT_DOUBLE_EQ(vehicle().measured()[Y], 2.0);
    EXPECT_DOUBLE_EQ(vehicle().measured()[Z], -3.0);
    EXPECT_NEAR(vehicle().measured()[YAW], 0.5, 1e-9);
}

TEST_F(MissionTest, ReleaseClearsTargets) {
    vehicle().moveTo({1.0, 2.0, -1.0, UNSET, UNSET, 0.5});
    std_msgs::msg::Bool kill;
    kill.data = true;
    node->kill_callback(kill);
    kill.data = false;
    node->kill_callback(kill);
    for (const double target : vehicle().targets) {
        EXPECT_TRUE(std::isnan(target));
    }
}

TEST_F(MissionTest, MoveWaitsForArrival) {
    auto t = tree(R"(<Move z="-1.0"/>)");
    EXPECT_EQ(stuck(t, 200ms), BT::NodeStatus::RUNNING);
    EXPECT_EQ(arriving(t), BT::NodeStatus::SUCCESS);
    EXPECT_DOUBLE_EQ(vehicle().targets[Z], -1.0);
    EXPECT_EQ(sent().mode[X], SetpointMsg::KEEP);
}

TEST_F(MissionTest, MoveThatCannotArriveTimesOutAndHolds) {
    auto t = tree(R"(<Move z="-1.0" timeout_msec="100"/>)");
    EXPECT_EQ(stuck(t), BT::NodeStatus::FAILURE);
    EXPECT_EQ(sent().mode[Z], SetpointMsg::HOLD);
    EXPECT_EQ(sent().mode[X], SetpointMsg::KEEP);
}

TEST_F(MissionTest, RejectedMoveFailsAtOnce) {
    auto t = tree(R"(<Move z="-1.0"/>)");
    EXPECT_EQ(t.tickOnce(), BT::NodeStatus::RUNNING);
    arrive();
    vehicle().error->command_rejected = true;
    EXPECT_EQ(t.tickOnce(), BT::NodeStatus::FAILURE);
}

TEST_F(MissionTest, HaltedMoveHolds) {
    auto t = tree(R"(<Move x="3.0" y="0.0"/>)");
    EXPECT_EQ(t.tickOnce(), BT::NodeStatus::RUNNING);
    t.haltTree();
    EXPECT_EQ(sent().mode[X], SetpointMsg::HOLD);
    EXPECT_TRUE(std::isnan(vehicle().targets[X]));
}

TEST_F(MissionTest, BadPortsFailWithoutMoving) {
    for (const char *body : {
             R"(<Move x="{@not_set}"/>)",
             R"(<Move/>)",
             R"(<Move z="-1.0" altitude="1.0"/>)",
             R"(<Move altitude="0.0"/>)",
             R"(<Move frame="gate" x="1.0"/>)",
             R"(<Velocity/>)",
             R"(<Spin rate="0.0"/>)",
             R"(<WaitForProp/>)",
         }) {
        factory.clearRegisteredBehaviorTrees();
        auto t = tree(body);
        EXPECT_EQ(t.tickOnce(), BT::NodeStatus::FAILURE) << body;
        EXPECT_EQ(sent().id, 0u) << body;
    }
}

TEST_F(MissionTest, RelativeMoveIsForwardLeftUpFromTheTarget) {
    // Facing odom +y: forward is +y and left is -x.
    vehicle().targets = {0.0, 0.0, -1.0, UNSET, UNSET, M_PI_2};
    vehicle().pose = {5.0, 5.0, -1.0, 0.0, 0.0, M_PI_2};  // drifted: must not matter
    auto t = tree(R"(<Move frame="relative" x="1.0" y="2.0" z="-0.5" yaw="0.5"/>)");
    EXPECT_EQ(arriving(t), BT::NodeStatus::SUCCESS);
    EXPECT_NEAR(vehicle().targets[X], -2.0, 1e-9);
    EXPECT_NEAR(vehicle().targets[Y], 1.0, 1e-9);
    EXPECT_DOUBLE_EQ(vehicle().targets[Z], -1.5);
    EXPECT_NEAR(vehicle().targets[YAW], M_PI_2 + 0.5, 1e-9);
}

TEST_F(MissionTest, RelativeMoveStartsFromWhereTheVehicleIsOnAxesWithoutATarget) {
    vehicle().pose = {3.0, 0.5, -1.0, 0.0, 0.0, 0.0};
    auto t = tree(R"(<Move frame="relative" x="1.0"/>)");
    EXPECT_EQ(arriving(t), BT::NodeStatus::SUCCESS);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 4.0);
    EXPECT_DOUBLE_EQ(vehicle().targets[Y], 0.5);
}

TEST_F(MissionTest, RelativeUpRaisesAnAltitude) {
    auto t = tree(R"(<Sequence><Move altitude="1.0"/><Move frame="relative" z="0.5"/></Sequence>)");
    EXPECT_EQ(arriving(t), BT::NodeStatus::SUCCESS);
    EXPECT_TRUE(sent().altitude);
    EXPECT_DOUBLE_EQ(sent().position[Z], 1.5);
}

TEST_F(MissionTest, MoveTakesOffsetsInThePropsFrame) {
    // Facing through the gate is facing +y: forward is +y, left is -x.
    see("gate", 5.0, 2.0, -0.2, M_PI_2);
    auto t = tree(R"(<Move frame="gate" x="-2.5" y="0.74" z="-0.9" yaw="0.0"/>)");
    EXPECT_EQ(stuck(t, 100ms), BT::NodeStatus::RUNNING);
    EXPECT_NEAR(vehicle().targets[X], 4.26, 1e-9);
    EXPECT_NEAR(vehicle().targets[Y], -0.5, 1e-9);
    EXPECT_NEAR(vehicle().targets[Z], -1.1, 1e-9);
    EXPECT_NEAR(vehicle().targets[YAW], M_PI_2, 1e-9);
    EXPECT_EQ(arriving(t), BT::NodeStatus::SUCCESS);
}

TEST_F(MissionTest, UnsetPropAxesKeepWhereTheTargetIsInThePropsFrame) {
    see("gate", 5.0, 0.0, -0.2, 0.0);
    vehicle().targets = {1.0, 0.3, -1.0, UNSET, UNSET, 0.0};
    auto t = tree(R"(<Move frame="gate" x="-1.0"/>)");
    EXPECT_EQ(arriving(t), BT::NodeStatus::SUCCESS);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 4.0);
    EXPECT_DOUBLE_EQ(vehicle().targets[Y], 0.3);
    EXPECT_DOUBLE_EQ(vehicle().targets[Z], -1.0);
}

TEST_F(MissionTest, MoveFollowsThePropsEstimate) {
    see("gate", 5.0, 0.0, -0.2, 0.0);
    auto t = tree(R"(<Move frame="gate" x="-1.0" y="0.0"/>)");
    EXPECT_EQ(t.tickOnce(), BT::NodeStatus::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 4.0);
    see("gate", 5.05, 0.0, -0.2, 0.0);
    EXPECT_EQ(t.tickOnce(), BT::NodeStatus::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 4.0);  // within RETARGET
    arrive();
    see("gate", 5.5, 0.3, -0.2, 0.0);
    EXPECT_EQ(t.tickOnce(), BT::NodeStatus::RUNNING);  // the arrival was at the old target
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 4.5);
    EXPECT_DOUBLE_EQ(vehicle().targets[Y], 0.3);
    arrive();
    EXPECT_EQ(t.tickOnce(), BT::NodeStatus::SUCCESS);
}

TEST_F(MissionTest, VelocityStreamsUntilHaltedThenHolds) {
    auto t = tree(R"(<Velocity x="0.25" z="-0.1"/>)");
    EXPECT_EQ(stuck(t, 600ms), BT::NodeStatus::RUNNING);
    EXPECT_EQ(sent().mode[X], SetpointMsg::VELOCITY);
    EXPECT_GT(sent().header.stamp.nanosec + sent().header.stamp.sec, 0u);
    const std::uint64_t streamed = sent().id;
    EXPECT_EQ(stuck(t, 400ms), BT::NodeStatus::RUNNING);
    EXPECT_GT(sent().id, streamed);  // resent before STREAM_TIMEOUT
    t.haltTree();
    EXPECT_EQ(sent().mode[X], SetpointMsg::HOLD);
    EXPECT_EQ(sent().mode[Z], SetpointMsg::HOLD);
    EXPECT_EQ(sent().mode[YAW], SetpointMsg::KEEP);
}

TEST_F(MissionTest, VelocityForADurationThenHolds) {
    auto t = tree(R"(<Sequence><Script code="ms := 50"/><Velocity y="0.25" duration_msec="{ms}"/></Sequence>)");
    EXPECT_EQ(stuck(t), BT::NodeStatus::SUCCESS);
    EXPECT_EQ(sent().mode[Y], SetpointMsg::HOLD);
}

TEST_F(MissionTest, SpinHandsOverToTheFinalHeading) {
    vehicle().targets[YAW] = 0.3;
    auto t = tree(R"(<Spin yaw="-6.2831853"/>)");
    EXPECT_EQ(t.tickOnce(), BT::NodeStatus::RUNNING);
    EXPECT_EQ(sent().mode[YAW], SetpointMsg::VELOCITY);
    EXPECT_LT(sent().velocity[YAW], 0.0);
    EXPECT_EQ(simulate(t), BT::NodeStatus::SUCCESS);
    EXPECT_EQ(sent().mode[YAW], SetpointMsg::POSITION);
    EXPECT_NEAR(sent().position[YAW], 0.3, 1e-6);
}

TEST_F(MissionTest, SpinThatCannotTurnTimesOutHolding) {
    auto t = tree(R"(<Spin timeout_msec="100"/>)");
    EXPECT_EQ(stuck(t), BT::NodeStatus::FAILURE);
    EXPECT_EQ(sent().mode[YAW], SetpointMsg::HOLD);
}

TEST_F(MissionTest, StopAndSavePose) {
    vehicle().targets = {1.0, 2.0, -3.0, UNSET, UNSET, 0.5};
    auto t = tree(R"(<Sequence><SavePose yaw="{@entry_yaw}"/><Stop/></Sequence>)");
    EXPECT_EQ(stuck(t), BT::NodeStatus::SUCCESS);
    EXPECT_DOUBLE_EQ(t.rootBlackboard()->get<double>("entry_yaw"), 0.5);
    for (const std::size_t axis : {X, Y, Z, YAW}) {
        EXPECT_EQ(sent().mode[axis], SetpointMsg::HOLD);
    }
}

TEST_F(MissionTest, WaitForPropWaitsForEnoughSightings) {
    auto t = tree(R"(<WaitForProp prop="gate" min_seen="5"/>)");
    EXPECT_EQ(t.tickOnce(), BT::NodeStatus::RUNNING);
    see("gate", 5.0, 0.0, -0.2, 0.0, 4);
    EXPECT_EQ(t.tickOnce(), BT::NodeStatus::RUNNING);
    see("gate", 5.0, 0.0, -0.2, 0.0, 5);
    EXPECT_EQ(t.tickOnce(), BT::NodeStatus::SUCCESS);
}

TEST_F(MissionTest, WaitForPropGivesUp) {
    see("buoy", 5.0, 0.0, -0.2, 0.0);
    auto t = tree(R"(<WaitForProp prop="gate" timeout_msec="100"/>)");
    EXPECT_EQ(stuck(t), BT::NodeStatus::FAILURE);
}

TEST_F(MissionTest, ChooseGateLaneTakesTheRolesSide) {
    for (const auto &[role, y] : {std::pair{"SURVEY", 0.74}, std::pair{"SEARCH", -0.74}}) {
        node->role = role;
        see("gate", 5.0, 0.0, -0.2, 0.0);
        factory.clearRegisteredBehaviorTrees();
        auto t = tree(R"(<ChooseGateLane y="{lane}"/>)");
        EXPECT_EQ(t.tickOnce(), BT::NodeStatus::RUNNING);
        see("gate", 5.0, 0.0, -0.2, 0.0, 10, {{"left_panel", "SURVEY"}, {"right_panel", "SEARCH"}});
        EXPECT_EQ(t.tickOnce(), BT::NodeStatus::SUCCESS);
        EXPECT_DOUBLE_EQ(t.rootBlackboard()->get<double>("lane"), y) << role;
    }
}

TEST_F(MissionTest, TreesCanBranchOnTheRole) {
    for (const auto &[role, status] :
         {std::pair{"SEARCH", BT::NodeStatus::SUCCESS}, {"SURVEY", BT::NodeStatus::FAILURE}}) {
        node->role = role;
        factory.clearRegisteredBehaviorTrees();
        auto t = tree(R"(<ScriptCondition code="@role == 'SEARCH'"/>)");
        EXPECT_EQ(t.tickOnce(), status) << role;
    }
}

TEST_F(MissionTest, ChooseGateLaneFailsIfThePanelsAreNotRead) {
    see("gate", 5.0, 0.0, -0.2, 0.0);
    auto t = tree(R"(<ChooseGateLane y="{lane}" timeout_msec="100"/>)");
    EXPECT_EQ(stuck(t), BT::NodeStatus::FAILURE);
}

TEST_F(MissionTest, FindStepsAheadAndLooksAgain) {
    auto t = tree(R"(<SubTree ID="Find" prop="gate" attempts="2" step="2.0"/>)");
    bool stepped = false;
    const auto status = run(
        t,
        [&] {
            const SetpointMsg &last = sent();
            if (last.mode[X] == SetpointMsg::POSITION && last.position[X] > 1.9) {
                stepped = true;
            }
            if (stepped && last.mode[YAW] == SetpointMsg::VELOCITY) {
                see("gate", 5.0, 0.0, -0.2, 0.0);
            }
            if (last.mode[YAW] == SetpointMsg::VELOCITY) {
                vehicle().pose[YAW] = normalizeAngle(vehicle().pose[YAW] + 0.3);
            }
            arrive();
        },
        10s);
    EXPECT_TRUE(stepped);
    EXPECT_EQ(status, BT::NodeStatus::SUCCESS);
}

TEST_F(MissionTest, GateRunsThroughTheRolesLane) {
    node->role = "SEARCH";
    vehicle().pose[YAW] = 0.3;
    see("gate", 3.0, 1.0, -0.2, 0.2, 10, {{"left_panel", "SURVEY"}, {"right_panel", "SEARCH"}});
    auto t = tree(R"(<SubTree ID="Gate"/>)");
    EXPECT_EQ(simulate(t), BT::NodeStatus::SUCCESS);
    // 1.5 m through, in the right lane
    EXPECT_NEAR(vehicle().targets[X], 3.0 + 1.5 * std::cos(0.2) + 0.74 * std::sin(0.2), 1e-9);
    EXPECT_NEAR(vehicle().targets[Y], 1.0 + 1.5 * std::sin(0.2) - 0.74 * std::cos(0.2), 1e-9);
    EXPECT_NEAR(vehicle().targets[YAW], 0.2, 1e-9);
}

class ExecuteTest : public ::testing::Test {
   protected:
    // A mission file holding just `body`, loaded the way `mission` loads one.
    void load(const std::string &body) {
        const auto path = std::filesystem::path(::testing::TempDir()) / "execute_test_mission.xml";
        std::ofstream(path) << R"(<root BTCPP_format="4" main_tree_to_execute="Run"><BehaviorTree ID="Run">)" << body
                            << "</BehaviorTree></root>";
        node = std::make_shared<MissionNode>();
        node->mission = path.string();
        node->groot_port = 0;
        ASSERT_TRUE(node->load_mission());
        node->killed = false;
    }

    void expectStopped() {
        for (const std::size_t axis : {X, Y, Z, YAW}) {
            EXPECT_EQ(node->vehicle.last_sent.mode[axis], SetpointMsg::HOLD);
        }
    }

    std::shared_ptr<MissionNode> node;
};

TEST_F(ExecuteTest, KillEndsTheRun) {
    load(R"(<Sleep msec="20000"/>)");
    const auto started = std::chrono::steady_clock::now();
    std::thread execution([this] { node->execute(); });
    std::this_thread::sleep_for(300ms);
    node->killed = true;
    execution.join();
    EXPECT_LT(std::chrono::steady_clock::now() - started, 3s);
}

TEST_F(ExecuteTest, KillShorterThanATickEndsTheRun) {
    // Kill and release both arrive before either is taken; sub_control still re-zeroes the pose at the release.
    load(R"(<Sleep msec="20000"/>)");
    const auto kill_switch =
        node->create_publisher<std_msgs::msg::Bool>("kill_switch", rclcpp::QoS(1).transient_local());
    const auto matched = std::chrono::steady_clock::now() + 2s;
    while (kill_switch->get_subscription_count() == 0 && std::chrono::steady_clock::now() < matched) {
        std::this_thread::sleep_for(5ms);
    }
    ASSERT_GT(kill_switch->get_subscription_count(), 0u);

    const auto started = std::chrono::steady_clock::now();
    std::atomic<bool> ended{false};
    std::thread execution([this, &ended] {
        node->execute();
        ended = true;
    });
    std_msgs::msg::Bool kill;
    kill.data = true;
    kill_switch->publish(kill);
    kill.data = false;
    kill_switch->publish(kill);
    std::this_thread::sleep_for(300ms);
    while (!ended && std::chrono::steady_clock::now() - started < 3s) {
        rclcpp::spin_some(node);
        std::this_thread::sleep_for(5ms);
    }
    EXPECT_TRUE(ended);
    node->interrupt();
    execution.join();
}

TEST_F(ExecuteTest, FailedRunHoldsStill) {
    load(R"(<Sequence><Velocity x="0.25" duration_msec="100"/><AlwaysFailure/></Sequence>)");
    node->execute();
    expectStopped();
}

TEST_F(ExecuteTest, InterruptedRunHoldsStill) {
    // SIGINT or SIGTERM mid-run: the velocity the tree started must not carry on.
    load(R"(<Velocity x="0.25"/>)");
    const auto started = std::chrono::steady_clock::now();
    std::thread execution([this] { node->execute(); });
    std::this_thread::sleep_for(300ms);
    node->interrupt();
    execution.join();
    EXPECT_LT(std::chrono::steady_clock::now() - started, 3s);
    expectStopped();
}

}  // namespace
