// Need no other ROS node: tests write MissionNode's state as its callbacks would and tick trees on this thread.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <typeinfo>
#include <utility>
#include <variant>
#include <vector>

#include "fixture.hpp"
#include "rcutils/logging.h"
#include "std_msgs/msg/bool.hpp"

using namespace std::chrono_literals;
using SetpointMsg = Vehicle::SetpointMsg;
using Status = BT::NodeStatus;
using TaskMsg = MissionNode::TaskMsg;
using StatusMsg = MissionNode::StatusMsg;

namespace {

const auto *const ros_environment = ::testing::AddGlobalTestEnvironment(new RosEnvironment);

constexpr Axes XYZ = {true, true, true, false, false, false};
constexpr Axes Z_ONLY = {false, false, true, false, false, false};

std::string readFile(const std::filesystem::path &path) {
    std::stringstream text;
    text << std::ifstream(path).rdbuf();
    return text.str();
}

std::map<std::string, std::string> packagedFiles() {
    std::map<std::string, std::string> files;
    for (const char *directory : {"trees", "missions"}) {
        for (const auto &entry : std::filesystem::directory_iterator(RESOURCES / directory)) {
            files[std::string(directory) + "/" + entry.path().filename().string()] = readFile(entry.path());
        }
    }
    return files;
}

// The matches point into `text`.
std::vector<std::smatch> findAll(const std::string &text, const std::string &pattern) {
    static std::map<std::string, std::regex> patterns;
    const std::regex &regex = patterns.emplace(pattern, pattern).first->second;
    return {std::sregex_iterator(text.begin(), text.end(), regex), std::sregex_iterator()};
}

class MissionTest : public ::testing::Test {
   protected:
    void SetUp() override {
        node = std::make_shared<MissionNode>();
        clock = std::make_unique<TestClock>();
        node->killed = false;
        node->armed = true;
        addTools(*node);
        node->registerNodes(factory);
        registerTrees(factory);
        // At depth, with nothing to do yet.
        vehicle().pose[Z] = -1.0;
    }

    BT::Tree tree(const std::string &body) {
        factory.clearRegisteredBehaviorTrees();
        registerTrees(factory);
        factory.registerBehaviorTreeFromText(R"(<root BTCPP_format="4"><BehaviorTree ID="Test">)" + body +
                                             "</BehaviorTree></root>");
        auto blackboard = BT::Blackboard::create();
        node->initBlackboard(*blackboard);
        return factory.createTree("Test", blackboard);
    }

    // sub_control reporting the last command taken up, `off` its target, or turned by `turned`.
    Vehicle::ErrorMsg report(const double off = 0.0, const double turned = 0.0) {
        Vehicle::ErrorMsg error;
        error.command_id = vehicle().last_sent.id;
        error.mode.fill(SetpointMsg::POSITION);
        error.altitude = vehicle().altitude;
        error.xy_measured = error.z_measured = true;
        error.pos_error[sent().mode[X] == SetpointMsg::POSITION ? X : Z] = off;
        error.att_error[2] = turned;
        return error;
    }

    void arrive() { vehicle().onError(report()); }

    // Ticks until not RUNNING or `limit` of the mission's time passes, calling `step` after each tick.
    Status run(BT::Tree &tree, const std::function<void()> &step, const std::chrono::milliseconds limit = 60s) {
        Status status = tree.tickExactlyOnce();
        for (auto left = limit; status == Status::RUNNING && left > 0ms; left -= 50ms) {
            step();
            clock->advance(50ms);
            status = tree.tickExactlyOnce();
        }
        return status;
    }

    Status arriving(BT::Tree &tree, const std::chrono::milliseconds limit = 60s) {
        return run(tree, [this] { arrive(); }, limit);
    }

    // Taken up, but getting nowhere.
    Status stuck(BT::Tree &tree, const std::chrono::milliseconds limit = 600s, const double off = 2.0) {
        return run(tree, [this, off] { vehicle().onError(report(off)); }, limit);
    }

    // Arrives at every target, and turns 0.05 rad per tick while given a yaw rate.
    Status simulate(BT::Tree &tree, const std::chrono::milliseconds limit = 600s) {
        return run(
            tree,
            [this] {
                turn();
                arrive();
            },
            limit);
    }

    void turn() {
        const SetpointMsg &last = vehicle().last_sent;
        if (last.mode[YAW] == SetpointMsg::VELOCITY) {
            vehicle().pose[YAW] = normalizeAngle(vehicle().pose[YAW] + std::copysign(0.05, last.velocity[YAW]));
        } else if (last.mode[YAW] == SetpointMsg::POSITION) {
            vehicle().pose[YAW] = last.position[YAW];
        }
    }

    void see(const std::vector<Prop> &props) {
        MissionNode::PropArray message;
        message.props = props;
        node->props_callback(node->vision, message);
    }
    void see(const Prop &prop) { see(std::vector<Prop>{prop}); }

    Vehicle &vehicle() { return node->vehicle; }
    const SetpointMsg &sent() { return vehicle().last_sent; }

    std::shared_ptr<MissionNode> node;
    std::unique_ptr<TestClock> clock;
    BT::BehaviorTreeFactory factory;
};

// The files

TEST_F(MissionTest, EveryPackagedMissionLoads) {
    std::size_t count = 0;
    for (const auto &entry : std::filesystem::directory_iterator(RESOURCES / "missions")) {
        try {
            auto blackboard = BT::Blackboard::create();
            node->initBlackboard(*blackboard);
            const BT::Tree loaded = factory.createTreeFromFile(entry.path(), blackboard);
        } catch (const std::exception &error) {
            ADD_FAILURE() << entry.path().filename() << ": " << error.what();
        }
        ++count;
    }
    EXPECT_GT(count, 0u);
}

TEST_F(MissionTest, TreeIdsAreUnique) {
    // trees/ and missions/ share one factory, where a duplicate ID silently replaces the first.
    std::map<std::string, std::string> trees;
    for (const auto &[file, xml] : packagedFiles()) {
        for (const auto &match : findAll(xml, R"re(<BehaviorTree ID="(\w+)")re")) {
            const auto [first, unique] = trees.emplace(match.str(1), file);
            EXPECT_TRUE(unique) << match[1] << " is defined in " << first->second << " and " << file;
        }
    }
    EXPECT_GT(trees.size(), 0u);
}

TEST_F(MissionTest, NoTreeUsesWallTime) {
    // These run on the steady clock, in simulation too, and Timeout halts its child from another thread.
    for (const auto &[file, xml] : packagedFiles()) {
        EXPECT_TRUE(findAll(xml, R"(<(Sleep|Delay|Timeout)\b)").empty()) << file << " should use Wait or Task";
    }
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
        const std::string tag = "<" + BT::toStr(manifest.type) + " ID=\"" + id + "\"";
        const std::size_t begin = project.find(tag);
        ASSERT_NE(begin, std::string::npos) << id << " is not modelled";
        const std::string model = project.substr(begin, project.find("ID=", begin + tag.size()) - begin);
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
    for (const auto &match : findAll(project, R"re(<(Action|Condition|Decorator|Control) ID="(\w+)")re")) {
        EXPECT_EQ(registered.count(match[2]), 1u) << match[2] << " is modelled but not registered";
    }
    for (const auto &[file, xml] : packagedFiles()) {
        EXPECT_NE(project.find("<include path=\"" + file + "\"/>"), std::string::npos) << file << " is not in it";
    }
}

TEST_F(MissionTest, GrootProjectModelsEverySubtree) {
    // BehaviorTree.CPP checks a SubTree's ports against the model in its file, but lets one it does not know pass.
    const auto portsOf = [](const std::string &xml, const std::string &id) {
        std::set<std::string> ports;
        for (const auto &model : findAll(xml, "<SubTree ID=\"" + id + "\">([\\s\\S]*?)</SubTree>")) {
            const std::string body = model[1];
            for (const auto &port : findAll(body, R"re(name="(\w+)"( default="[^"]*")?)re")) {
                ports.insert(port[0]);
            }
        }
        return ports;
    };
    const std::string project = readFile(RESOURCES / "Project.btproj");
    const auto files = packagedFiles();
    for (const auto &[file, xml] : files) {
        for (const auto &tree : findAll(xml, R"re(<BehaviorTree ID="(\w+)")re")) {
            const std::string id = tree[1];
            if (file.starts_with("trees/")) {
                EXPECT_NE(project.find("<SubTree ID=\"" + id + "\""), std::string::npos) << id << " is not modelled";
            }
            const std::string models = xml.substr(std::min(xml.find("<TreeNodesModel>"), xml.size()));
            EXPECT_EQ(portsOf(models, id), portsOf(project, id)) << id << " in " << file << " and in the project";
        }
        const std::string trees = xml.substr(0, xml.find("<TreeNodesModel>"));
        for (const auto &use : findAll(trees, R"re(<SubTree ID="(\w+)"([^>]*)>)re")) {
            const std::string attributes = use[2];
            for (const auto &port : findAll(attributes, R"re(\s([a-z]\w*)=")re")) {
                bool known = false;
                for (const std::string &declared : portsOf(project, use[1])) {
                    known = known || declared.starts_with("name=\"" + port.str(1) + "\"");
                }
                EXPECT_TRUE(known) << file << ": " << use[1] << " has no port " << port[1];
            }
        }
    }
}

// Vehicle

TEST_F(MissionTest, NormalizeAngleWrapsAnyAngle) {
    EXPECT_DOUBLE_EQ(normalizeAngle(0.5), 0.5);
    EXPECT_NEAR(normalizeAngle(2.0 * M_PI + 0.5), 0.5, 1e-12);
    EXPECT_NEAR(normalizeAngle(-3.5 * M_PI), 0.5 * M_PI, 1e-12);
    EXPECT_TRUE(std::isnan(normalizeAngle(UNSET)));
}

TEST_F(MissionTest, VehicleCommandsOnlyTheAxesItNames) {
    vehicle().targets[X] = 1.0;
    vehicle().moveTo({UNSET, 2.0, -1.0, UNSET, UNSET, UNSET}, false, 0.5);
    EXPECT_EQ(sent().mode[X], SetpointMsg::POSITION);  // x and y share a mode
    EXPECT_DOUBLE_EQ(sent().position[X], 1.0);
    EXPECT_DOUBLE_EQ(sent().position[Y], 2.0);
    EXPECT_DOUBLE_EQ(sent().speed, 0.5);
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
    EXPECT_EQ(vehicle().progress(first, Z_ONLY), Vehicle::Progress::PENDING);
    arrive();
    EXPECT_EQ(vehicle().progress(first, Z_ONLY), Vehicle::Progress::ARRIVED);
    const std::uint64_t second = vehicle().moveTo({UNSET, UNSET, -1.5, UNSET, UNSET, UNSET});
    EXPECT_EQ(vehicle().progress(second, Z_ONLY), Vehicle::Progress::PENDING);
}

TEST_F(MissionTest, ZeroErrorIsArrivalOnlyWhereSubControlMeansIt) {
    const std::uint64_t id = vehicle().moveTo({1.0, 0.0, -1.0, UNSET, UNSET, UNSET});
    auto error = report();
    error.xy_measured = false;
    vehicle().onError(error);
    EXPECT_EQ(vehicle().progress(id, XYZ), Vehicle::Progress::MOVING);
    EXPECT_EQ(vehicle().progress(id, Z_ONLY), Vehicle::Progress::ARRIVED);
    EXPECT_EQ(vehicle().progress(id, XYZ, 0.25, 0.1, true), Vehicle::Progress::ARRIVED);  // by dead reckoning
    error = report();
    error.mode[Z] = SetpointMsg::HOLD;  // sub_control lost the altitude, or something else took the axis
    vehicle().onError(error);
    EXPECT_EQ(vehicle().progress(id, XYZ), Vehicle::Progress::LOST);
    error = report();
    error.altitude = true;
    vehicle().onError(error);
    EXPECT_EQ(vehicle().progress(id, XYZ), Vehicle::Progress::LOST);
}

TEST_F(MissionTest, NoRejectionIsHiddenByALaterCommand) {
    const std::uint64_t before = vehicle().moveTo({0.0, 0.0, UNSET, UNSET, UNSET, UNSET});
    arrive();
    const std::uint64_t first = vehicle().moveTo({3.0, 0.0, UNSET, UNSET, UNSET, UNSET});
    const std::uint64_t second = vehicle().moveTo({UNSET, UNSET, UNSET, UNSET, UNSET, 1.0});
    // Both were refused in one cycle, of which control/error names the last.
    auto error = report();
    error.command_rejected = true;
    error.rejected_id = second;
    vehicle().onError(error);
    EXPECT_EQ(vehicle().progress(first, XYZ), Vehicle::Progress::REJECTED);
    EXPECT_EQ(vehicle().progress(second, {false, false, false, false, false, true}), Vehicle::Progress::REJECTED);
    EXPECT_NE(vehicle().progress(before, XYZ), Vehicle::Progress::REJECTED);
    // It keeps naming that one after later commands are taken up.
    const std::uint64_t third = vehicle().moveTo({3.0, 0.0, UNSET, UNSET, UNSET, UNSET});
    error = report();
    error.rejected_id = second;
    vehicle().onError(error);
    EXPECT_EQ(vehicle().progress(third, XYZ), Vehicle::Progress::ARRIVED);
}

TEST_F(MissionTest, OdometryIsTakenUnchanged) {
    nav_msgs::msg::Odometry odometry;
    odometry.child_frame_id = "marlin_v3/base_link";
    odometry.pose.pose.position.y = 2.0;
    odometry.pose.pose.position.z = -3.0;
    odometry.pose.pose.orientation.w = std::cos(0.25);
    odometry.pose.pose.orientation.z = std::sin(0.25);  // yaw 0.5, a turn left
    odometry.twist.twist.linear.y = 0.1;
    vehicle().onOdometry(odometry);
    EXPECT_DOUBLE_EQ(vehicle().measured()[Y], 2.0);
    EXPECT_DOUBLE_EQ(vehicle().measured()[Z], -3.0);
    EXPECT_NEAR(vehicle().measured()[YAW], 0.5, 1e-9);
    EXPECT_FALSE(vehicle().still());
    odometry.twist.twist.linear.y = 0.02;
    vehicle().onOdometry(odometry);
    EXPECT_TRUE(vehicle().still());
}

TEST_F(MissionTest, DepthStaysBetweenCeilingAndFloor) {
    const auto depth = [&](const double z) {
        vehicle().moveTo({UNSET, UNSET, z, UNSET, UNSET, UNSET});
        return sent().position[Z];
    };
    EXPECT_DOUBLE_EQ(depth(1.0), -0.55);
    EXPECT_DOUBLE_EQ(depth(-0.2), -0.55);
    EXPECT_DOUBLE_EQ(depth(-3.0), -1.75);
    EXPECT_DOUBLE_EQ(depth(-1.2), -1.2);
    EXPECT_FALSE(sent().surfacing);
    vehicle().moveTo({UNSET, UNSET, 0.05, UNSET, UNSET, UNSET}, true);
    EXPECT_DOUBLE_EQ(sent().position[Z], Vehicle::MIN_ALTITUDE);
    // Closing, the jaws reach 4 cm further down than where they grasp.
    EXPECT_GT(Vehicle::MIN_ALTITUDE + node->tool("grasp_link")->getOrigin().z() - 0.04, 0.05);

    vehicle().pose[Z] = -0.5;
    vehicle().drive({UNSET, UNSET, 0.2, UNSET, UNSET, UNSET});
    EXPECT_EQ(sent().mode[Z], SetpointMsg::POSITION);
    EXPECT_DOUBLE_EQ(sent().position[Z], -0.55);
    vehicle().pose[Z] = -1.2;
    vehicle().drive({UNSET, UNSET, 0.2, UNSET, UNSET, UNSET});
    EXPECT_EQ(sent().mode[Z], SetpointMsg::VELOCITY);
}

TEST_F(MissionTest, NothingMovesSidewaysAtTheSurface) {
    vehicle().pose[Z] = -0.3;
    vehicle().rise(0.3, 0.5);
    EXPECT_TRUE(sent().surfacing);
    vehicle().moveTo({UNSET, UNSET, UNSET, UNSET, UNSET, 1.0});  // turning on the spot is fine
    EXPECT_EQ(sent().mode[Z], SetpointMsg::KEEP);
    vehicle().drive({0.2, UNSET, UNSET, UNSET, UNSET, UNSET});
    EXPECT_DOUBLE_EQ(sent().position[Z], -0.55);
    vehicle().rise(0.3, 0.5);
    vehicle().moveTo({1.0, 0.0, UNSET, UNSET, UNSET, UNSET});
    EXPECT_EQ(sent().mode[Z], SetpointMsg::POSITION);
    EXPECT_DOUBLE_EQ(sent().position[Z], -0.55);
    // On the way down it is left alone.
    vehicle().moveTo({UNSET, UNSET, -1.2, UNSET, UNSET, UNSET});
    vehicle().moveTo({2.0, 0.0, UNSET, UNSET, UNSET, UNSET});
    EXPECT_EQ(sent().mode[Z], SetpointMsg::KEEP);
}

TEST_F(MissionTest, AStopLevelsATilt) {
    vehicle().moveTo({UNSET, UNSET, UNSET, 0.5, UNSET, UNSET});
    vehicle().stop();
    EXPECT_EQ(sent().mode[ROLL], SetpointMsg::POSITION);
    EXPECT_DOUBLE_EQ(sent().position[ROLL], 0.0);
    EXPECT_EQ(sent().mode[X], SetpointMsg::HOLD);
}

TEST_F(MissionTest, ALostCommandIsSentAgain) {
    const std::uint64_t id = vehicle().moveTo({3.0, 0.0, -1.0, UNSET, UNSET, 0.5}, false, 0.25);
    arrive();
    clock->advance(1s);
    arrive();
    EXPECT_FALSE(vehicle().unanswered());
    // sub_control crashed and came back, holding where it is.
    auto error = report();
    error.command_id = 0;
    vehicle().onError(error);
    EXPECT_EQ(vehicle().progress(id, XYZ), Vehicle::Progress::PENDING);
    clock->advance(600ms);
    vehicle().onError(error);
    EXPECT_TRUE(vehicle().unanswered());
    vehicle().resend();
    EXPECT_FALSE(vehicle().unanswered());
    EXPECT_GT(sent().id, id);
    EXPECT_DOUBLE_EQ(sent().position[X], 3.0);
    EXPECT_DOUBLE_EQ(sent().position[Z], -1.0);
    EXPECT_DOUBLE_EQ(sent().position[YAW], 0.5);
    EXPECT_DOUBLE_EQ(sent().speed, 0.25);
    arrive();
    EXPECT_EQ(vehicle().progress(id, XYZ), Vehicle::Progress::ARRIVED);
}

TEST_F(MissionTest, ANewRunForgetsTargetsAndProps) {
    MissionNode::PoseReset reset;
    reset.new_run = true;
    node->reset_callback(reset);
    vehicle().moveTo({1.0, 2.0, -1.0, UNSET, UNSET, 0.5});
    see(makeProp("gate", 5.0, 0.0, -0.2));
    reset.header.stamp.sec = 100;
    node->reset_callback(reset);
    for (const double target : vehicle().targets) {
        EXPECT_TRUE(std::isnan(target));
    }
    EXPECT_EQ(node->prop("gate"), nullptr);
}

TEST_F(MissionTest, APoseResetDuringTheRunCarriesEverythingOver) {
    MissionNode::PoseReset reset;
    reset.new_run = true;
    node->reset_callback(reset);
    vehicle().pose = {2.0, 1.0, -1.0, 0.0, 0.0, M_PI_2};
    see(makeProp("gate", 5.0, 1.0, -0.2, 0.3));
    auto t = tree(R"(<Move x="4.0" y="1.0" yaw="1.5707963"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);

    // The EKF started again where the vehicle is: that is odom's origin now.
    reset.new_run = false;
    reset.count = 1;
    reset.x = 2.0;
    reset.y = 1.0;
    reset.yaw = M_PI_2;
    node->reset_callback(reset);
    // Ahead of the start is to the right of the vehicle, which looks along the old y.
    EXPECT_NEAR(sent().position[X], 0.0, 1e-9);
    EXPECT_NEAR(sent().position[Y], -2.0, 1e-9);
    EXPECT_NEAR(sent().position[YAW], 0.0, 1e-6);
    nav_msgs::msg::Odometry odometry;
    odometry.pose.pose.position.y = -2.0;
    odometry.pose.pose.position.z = -1.0;
    odometry.pose.pose.orientation.w = 1.0;
    vehicle().onOdometry(odometry);
    EXPECT_NEAR(vehicle().measured()[X], 4.0, 1e-9);
    EXPECT_NEAR(vehicle().measured()[Y], 1.0, 1e-9);
    EXPECT_NEAR(vehicle().measured()[YAW], M_PI_2, 1e-9);
    EXPECT_EQ(arriving(t), Status::SUCCESS);
    // What sub_vision said in the old frame is not taken for the new one, and what it says in the new one is.
    see(makeProp("gate", 5.0, 1.0, -0.2, 0.3));
    EXPECT_NEAR(node->prop("gate")->pose.pose.position.x, 5.0, 1e-9);
    clock->advance(2s);
    see(makeProp("gate", 0.0, -3.0, -0.2, 0.3 - M_PI_2));
    EXPECT_NEAR(node->prop("gate")->pose.pose.position.x, 5.0, 1e-9);
    EXPECT_NEAR(node->prop("gate")->pose.pose.position.y, 1.0, 1e-9);
    EXPECT_NEAR(origin(*node->prop("gate"))[YAW], 0.3, 1e-9);
}

// Move

TEST_F(MissionTest, MoveWaitsForArrival) {
    auto t = tree(R"(<Move z="-1.2"/>)");
    EXPECT_EQ(stuck(t, 2s), Status::RUNNING);
    EXPECT_EQ(arriving(t), Status::SUCCESS);
    EXPECT_DOUBLE_EQ(vehicle().targets[Z], -1.2);
    EXPECT_EQ(sent().mode[X], SetpointMsg::KEEP);
}

TEST_F(MissionTest, MoveThatCannotArriveTimesOutAndHolds) {
    auto t = tree(R"(<Move z="-1.2" timeout_msec="2000"/>)");
    EXPECT_EQ(stuck(t, 3s), Status::FAILURE);
    EXPECT_EQ(sent().mode[Z], SetpointMsg::HOLD);
    EXPECT_EQ(sent().mode[X], SetpointMsg::KEEP);
}

TEST_F(MissionTest, BlockedMoveFailsLongBeforeItsDeadline) {
    vehicle().pose[X] = 4.0;
    auto t = tree(R"(<Move x="10.0" y="0.0"/>)");
    const double started = clock->seconds();
    EXPECT_EQ(stuck(t, 8s), Status::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 10.0);
    EXPECT_EQ(stuck(t, 1s), Status::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 3.5);  // back the way it came
    EXPECT_EQ(arriving(t), Status::FAILURE);
    EXPECT_NEAR(clock->seconds() - started, 9.0, 0.5);
    EXPECT_EQ(sent().mode[X], SetpointMsg::HOLD);
    // Slow is not stuck.
    auto slow = tree(R"(<Move x="10.0" y="0.0" speed="0.1"/>)");
    double left = 6.0;
    const auto crawl = [&] {
        left = std::max(left - 0.001, 0.0);
        vehicle().pose[X] = 10.0 - left;
        vehicle().onError(report(left));
    };
    EXPECT_EQ(run(slow, crawl, 600s), Status::SUCCESS);
    // Nor is one that is nearly there and settling.
    auto fine = tree(R"(<Move x="10.0" y="0.0" tolerance="0.02" timeout_msec="30000"/>)");
    EXPECT_EQ(stuck(fine, 29s, 0.05), Status::RUNNING);
    // Held 20 cm short of it, it would push for as long as that.
    auto held = tree(R"(<Move x="10.0" y="0.0" tolerance="0.15" timeout_msec="30000"/>)");
    const double sent_at = clock->seconds();
    EXPECT_EQ(stuck(held, 29s, 0.2), Status::FAILURE);
    EXPECT_NEAR(clock->seconds() - sent_at, 8.0, 1.0);
}

TEST_F(MissionTest, SlidingAlongSomethingIsNoProgress) {
    double left = 6.0;
    const auto slide = [&] { vehicle().onError(report(left -= 0.001)); };  // 2 cm/s
    auto t = tree(R"(<Move x="10.0" y="0.0"/>)");
    EXPECT_EQ(run(t, slide, 7s), Status::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 10.0);
    EXPECT_EQ(run(t, slide, 2s), Status::RUNNING);
    EXPECT_LT(vehicle().targets[X], 1.0);  // backing off
}

TEST_F(MissionTest, ToAndFroIsNoProgress) {
    // What it is held by is seen now here, now there, so that the way around it leads to one side and then to the
    // other: it turns to each, and is pulled a little that way.
    node->parameters.obstacles = OBSTACLES;
    for (const double pulled : {0.0, 0.1}) {
        node->bumps.clear();
        vehicle().pose = {2.5, 0.0, -1.0, 0.0, 0.0, 0.0};
        double time = 0.0;
        auto t = tree(R"(<Move x="6.0" y="0.0" face="true" around="true"/>)");
        const auto held = [&] {
            const double side = std::fmod(time += 0.05, 2.0) < 1.0 ? 1.0 : -1.0;
            see(makeProp("slalom_1", 3.0, 0.3 * side, -1.2));
            Pose &pose = vehicle().pose;
            const Pose &target = vehicle().targets;
            pose[YAW] += std::clamp(normalizeAngle(target[YAW] - pose[YAW]), -0.05, 0.05);
            pose[Y] = std::clamp(pose[Y] + std::copysign(0.02, target[Y] - pose[Y]), -pulled, pulled);
            vehicle().onError(
                report(std::hypot(target[X] - pose[X], target[Y] - pose[Y]), normalizeAngle(target[YAW] - pose[YAW])));
        };
        EXPECT_EQ(run(t, held, 10s), Status::RUNNING);
        EXPECT_EQ(node->bumps.size(), 1u) << "it backs off by now";
    }
}

TEST_F(MissionTest, ACaughtVehicleBacksStraightOut) {
    vehicle().pose = {4.0, 0.0, -1.0, 0.0, 0.0, M_PI_2};
    auto t = tree(R"(<Move x="10.0" y="0.0"/>)");
    EXPECT_EQ(stuck(t, 9s), Status::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 3.5);
    EXPECT_EQ(stuck(t, 5s, 0.5), Status::RUNNING);  // nor that way
    EXPECT_NEAR(vehicle().targets[X], 4.0, 1e-9);
    EXPECT_NEAR(vehicle().targets[Y], -0.5, 1e-9);
    EXPECT_EQ(arriving(t), Status::FAILURE);
    EXPECT_EQ(sent().mode[X], SetpointMsg::HOLD);
}

TEST_F(MissionTest, ABlockedTurnIsGivenUpAndBackedOutOf) {
    // Beside a pole: as long as it wants to turn, the pole holds it.
    vehicle().pose = {4.0, 0.0, -1.0, 0.0, 0.0, 0.2};
    auto turning = tree(R"(<Move yaw="1.5"/>)");
    Pose back = UNSET_POSE;
    const auto held = [&] {
        back = std::isfinite(vehicle().targets[X]) ? vehicle().targets : back;
        vehicle().onError(report(0.0, 1.3));
    };
    EXPECT_EQ(run(turning, held, 20s), Status::FAILURE);
    EXPECT_NEAR(back[X], 4.0 - 0.5 * std::cos(0.2), 1e-9);
    EXPECT_NEAR(back[Y], -0.5 * std::sin(0.2), 1e-9);
    EXPECT_DOUBLE_EQ(back[YAW], 0.2);
    // On the way somewhere too.
    auto going = tree(R"(<Move x="10.0" y="0.0" yaw="1.5"/>)");
    EXPECT_EQ(stuck(going, 9s), Status::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 3.5);
    EXPECT_DOUBLE_EQ(vehicle().targets[YAW], 0.2);
    // But at the surface nothing moves sideways.
    vehicle().stop();
    vehicle().rise(0.3, 0.6);
    back = UNSET_POSE;
    auto facing = tree(R"(<Move yaw="1.5"/>)");
    EXPECT_EQ(run(facing, held, 20s), Status::FAILURE);
    EXPECT_TRUE(std::isnan(back[X]));
    EXPECT_TRUE(vehicle().surfacing());
}

TEST_F(MissionTest, RejectedMoveFailsAtOnce) {
    auto t = tree(R"(<Move z="-1.2"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    auto error = report();
    error.command_rejected = true;
    error.rejected_id = error.command_id;
    vehicle().onError(error);
    EXPECT_EQ(t.tickExactlyOnce(), Status::FAILURE);
}

TEST_F(MissionTest, HaltedMoveHolds) {
    auto t = tree(R"(<Move x="3.0" y="0.0"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    t.haltTree();
    EXPECT_EQ(sent().mode[X], SetpointMsg::HOLD);
    EXPECT_TRUE(std::isnan(vehicle().targets[X]));
}

TEST_F(MissionTest, BadPortsFailWithoutMoving) {
    see(makeProp("gate", 5.0, 0.0, -0.2));
    for (const char *body : {
             R"(<Move x="{@not_set}"/>)",
             R"(<Move/>)",
             R"(<Move z="-1.0" altitude="1.0"/>)",
             R"(<Move altitude="0.0"/>)",
             R"(<Move frame="table" x="1.0"/>)",
             R"(<Move x="1.0" speed="1.5"/>)",
             R"(<Move x="1.0" tolerance="0.0"/>)",
             R"(<Move frame="gate" x="1.0" tool="laser_link"/>)",
             R"(<Move frame="relative" x="1.0" tool="dropper_0_link"/>)",
             R"(<Move frame="gate" x="1.0" tool="dropper_0_link" around="true"/>)",
             R"(<Velocity/>)",
             R"(<Spin rate="0.0"/>)",
             R"(<Spiral spacing="0.0"/>)",
             R"(<Surface/>)",
             R"(<WaitForProp/>)",
         }) {
        auto t = tree(body);
        EXPECT_EQ(t.tickExactlyOnce(), Status::FAILURE) << body;
        EXPECT_EQ(sent().id, 0u) << body;
    }
}

// How far a leg passes from a point.
double beside(const Point &point, const Point &a, const Point &b) {
    const double along = std::pow(distance(a, b), 2);
    const double part = along > 0.0 ? ((point.x - a.x) * (b.x - a.x) + (point.y - a.y) * (b.y - a.y)) / along : 0.0;
    const double inside = std::clamp(part, 0.0, 1.0);
    return distance(point, {a.x + inside * (b.x - a.x), a.y + inside * (b.y - a.y)});
}

TEST(Route, IsStraightWhereNothingIsInTheWay) {
    EXPECT_EQ(route({0, 0}, {5, 1}, {}).size(), 1u);
    EXPECT_EQ(route({0, 0}, {5, 1}, {{{2, 3}, 0.1, 1.0}, {{-1, 0}, 0.1, 2.0}}).size(), 1u);
}

TEST(Route, LeavesWhatItIsBesideWithoutComingCloser) {
    const std::vector<Obstacle> pole = {{{0.4, 0.0}, 0.02, 0.7}};
    EXPECT_EQ(route({0, 0}, {-3, 0}, pole).size(), 1u);
    const auto past = route({0, 0}, {3, 0}, pole);
    ASSERT_GT(past.size(), 1u);
    EXPECT_GE(beside(pole[0].at, {0, 0}, past[0]), 0.3 - 1e-6);
}

TEST(Route, WhatItGoesOnTopOfIsNotInTheWay) {
    const std::vector<Obstacle> table = {{{5.0, 0.0}, 0.7, 1.5}};
    for (const Point &from : {Point{0, 0}, Point{4.98, 0.01}, Point{5.02, -0.01}, Point{7, 3}}) {
        for (const Point &to : {Point{5.0, 0.0}, Point{5.01, 0.01}, Point{5.4, 0.2}}) {
            EXPECT_EQ(route(from, to, table).size(), 1u) << from.x << " to " << to.x;
        }
    }
    // Nor when it leaves again.
    EXPECT_EQ(route({4.98, 0.0}, {9.0, 0.0}, table).size(), 1u);
    EXPECT_GT(route({2.0, 0.0}, {9.0, 0.0}, table).size(), 1u);
}

TEST(Route, SaysSoIfThereIsNoWay) {
    std::vector<Obstacle> ring;
    for (int i = 0; i < 12; ++i) {
        ring.push_back({{2.0 * std::cos(i * M_PI / 6.0), 2.0 * std::sin(i * M_PI / 6.0)}, 0.02, 0.7});
    }
    EXPECT_TRUE(route({0, 0}, {5, 0}, ring).empty());
}

TEST(Route, IsKeptToByAVehicleALittleBesideIt) {
    const std::vector<Obstacle> poles = {{{3.0, 0.0}, 0.02, 0.8}, {{6.0, 1.7}, 0.02, 0.8}, {{6.0, -1.7}, 0.02, 0.8}};
    const Point to = {9.0, 0.0};
    const auto way = route({0.0, 0.1}, to, poles);
    ASSERT_GT(way.size(), 1u);
    // At each corner the next leg is open, wherever within 7 cm of the corner the vehicle is.
    for (std::size_t i = 0; i + 1 < way.size(); ++i) {
        for (int k = 0; k < 8; ++k) {
            const Point near = {way[i].x + 0.07 * std::cos(k * M_PI_4), way[i].y + 0.07 * std::sin(k * M_PI_4)};
            EXPECT_LT(distance(route(near, to, poles).front(), way[i + 1]), 0.01) << i << " " << k;
        }
    }
}

TEST(Route, KeepsClearOfEverythingOnAnyCourse) {
    std::mt19937 random(1);
    std::uniform_real_distribution<double> anywhere(-1.0, 1.0);
    for (int run = 0; run < 200; ++run) {
        std::vector<Obstacle> obstacles;
        const auto row = [&](const double x, const double y, const double yaw) {
            for (const double left : {-1.5, 0.0, 1.5}) {
                obstacles.push_back({{x - left * std::sin(yaw), y + left * std::cos(yaw)}, 0.02, 0.72});
            }
        };
        row(0.0, 0.0, 0.3 * anywhere(random));
        const double yaw = anywhere(random);
        const Point slalom = {4.0 + anywhere(random), 3.0 * anywhere(random)};
        for (int i = 0; i < 3; ++i) {
            row(slalom.x + 2.0 * i * std::cos(yaw), slalom.y + 2.0 * i * std::sin(yaw), yaw);
        }
        const Point from = {5.0 + 8.0 * anywhere(random), 8.0 * anywhere(random)};
        const Point to = {5.0 + 8.0 * anywhere(random), 8.0 * anywhere(random)};
        const auto way = route(from, to, obstacles);
        ASSERT_FALSE(way.empty()) << run;
        EXPECT_EQ(distance(way.back(), to), 0.0);
        Point at = from;
        double leeway = 0.1;
        for (const Point &corner : way) {
            for (const auto &[pole, radius, berth] : obstacles) {
                EXPECT_GE(beside(pole, at, corner),
                          std::min({berth, distance(pole, at), distance(pole, corner)}) - leeway - 1e-5)
                    << run;
            }
            at = corner;
            leeway = 0.0;
        }
    }
}

TEST_F(MissionTest, GoesAroundWhatStandsInTheWay) {
    node->parameters.obstacles = OBSTACLES;
    see(makeProp("gate", 3.0, 0.0, -0.2));
    std::vector<Point> way = {{0.0, 0.0}};
    // At each target at once.
    const auto go = [&] {
        const Point to = {vehicle().targets[X], vehicle().targets[Y]};
        vehicle().pose[X] = to.x;
        vehicle().pose[Y] = to.y;
        if (distance(way.back(), to) > 0.0) {
            way.push_back(to);
        }
        arrive();
    };
    auto t = tree(R"(<Move x="6.0" y="0.2" face="true" around="true"/>)");
    EXPECT_EQ(run(t, go), Status::SUCCESS);
    EXPECT_NEAR(distance(way.back(), {6.0, 0.2}), 0.0, 1e-9);
    ASSERT_GT(way.size(), 2u);
    for (std::size_t i = 1; i < way.size(); ++i) {
        for (const double leg : {-1.475, 0.0, 1.475}) {
            EXPECT_GT(beside({3.0, leg}, way[i - 1], way[i]), 0.7);
        }
    }
    // Looking along each leg.
    EXPECT_NEAR(vehicle().targets[YAW], std::atan2(0.2 - way[way.size() - 2].y, 6.0 - way[way.size() - 2].x), 0.02);
    // Without being told to, straight through.
    vehicle().pose[X] = vehicle().pose[Y] = 0.0;
    auto through = tree(R"(<Move x="6.0" y="0.2"/>)");
    EXPECT_EQ(through.tickExactlyOnce(), Status::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 6.0);
}

TEST_F(MissionTest, GoesAnotherWayOnceSomethingComesIntoView) {
    node->parameters.obstacles = OBSTACLES;
    auto t = tree(R"(<Move x="6.0" y="0.0" around="true"/>)");
    EXPECT_EQ(stuck(t, 1s), Status::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[Y], 0.0);
    see(makeProp("slalom_2", 3.0, 0.0, -1.2));
    EXPECT_EQ(stuck(t, 500ms), Status::RUNNING);
    const Point corner = {vehicle().targets[X], vehicle().targets[Y]};
    EXPECT_GT(std::fabs(corner.y), 1.0);
    for (const double pole : {-1.524, 0.0, 1.524}) {
        EXPECT_GT(beside({3.0, pole}, {0.0, 0.0}, corner), 1.0);
    }
    // Arriving at a corner is not arriving.
    EXPECT_EQ(arriving(t, 2s), Status::RUNNING);
    // And back to the straight way if it was nothing.
    see(std::vector<Prop>{});
    EXPECT_EQ(stuck(t, 500ms), Status::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[Y], 0.0);
    EXPECT_EQ(arriving(t), Status::SUCCESS);
}

TEST_F(MissionTest, KeepsAWideBerthUntilWhereItEnds) {
    node->parameters.obstacles = OBSTACLES;
    // A row on the way, and another right behind where it is going.
    see({makeProp("slalom_1", 8.0, 0.0, -1.2), makeProp("slalom_2", 1.0, 0.0, -1.2)});
    vehicle().pose[X] = 14.0;
    auto t = tree(R"(<Move x="2.2" y="0.0" around="true"/>)");
    double nearest = 100.0;
    const auto go = [&] {
        const Point from = {vehicle().pose[X], vehicle().pose[Y]};
        const Point to = {vehicle().targets[X], vehicle().targets[Y]};
        for (const double pole : {-1.524, 0.0, 1.524}) {
            nearest = std::min(nearest, beside({8.0, pole}, from, to));
        }
        vehicle().pose[X] = to.x;
        vehicle().pose[Y] = to.y;
        arrive();
    };
    EXPECT_EQ(run(t, go), Status::SUCCESS);
    EXPECT_GT(nearest, 2.0);
}

TEST_F(MissionTest, GoesOverWhatIsFarEnoughBelow) {
    node->parameters.obstacles = OBSTACLES;
    see(makeProp("bin_SEARCH_1", 3.0, 0.0, -1.3));
    for (const auto &[z, over] : {std::pair{-0.9, true}, {-1.1, false}}) {
        vehicle().pose = {0.0, 0.0, z, 0.0, 0.0, 0.0};
        auto t = tree(R"(<Move x="6.0" y="0.0" around="true"/>)");
        EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
        EXPECT_EQ(vehicle().targets[X] == 6.0, over) << z;
        t.haltTree();
    }
}

TEST_F(MissionTest, WhatItRanIntoIsGoneAroundNextTime) {
    vehicle().pose[X] = 2.0;
    auto t = tree(R"(<Move x="6.0" y="0.0" around="true"/>)");
    EXPECT_EQ(stuck(t, 9s), Status::RUNNING);
    EXPECT_EQ(arriving(t), Status::FAILURE);
    auto again = tree(R"(<Move x="6.0" y="0.0" around="true"/>)");
    vehicle().pose[X] = 1.5;
    EXPECT_EQ(again.tickExactlyOnce(), Status::RUNNING);
    EXPECT_GT(std::fabs(vehicle().targets[Y]), 0.8);
    // Not being able to rise is nothing to go around.
    node->bumps.clear();
    auto up = tree(R"(<Move x="1.5" y="0.0" z="-0.7" around="true"/>)");
    EXPECT_EQ(stuck(up, 9s), Status::RUNNING);
    EXPECT_TRUE(node->bumps.empty());
}

TEST_F(MissionTest, HowItWasTurnedTellsWhereAPoleStoppedIt) {
    // Towards the side that it was held back on, whichever way it was going.
    struct Case {
        Point way;      // where it was sent, from where it is and as it was heading, m
        double turned;  // by the pole, rad
        Point pole;     // from its middle, as it is heading now
    };
    const auto turn = [](const Point &by, const double yaw) {
        return Point{by.x * std::cos(yaw) - by.y * std::sin(yaw), by.x * std::sin(yaw) + by.y * std::cos(yaw)};
    };
    const double heading = 0.3;
    for (const auto &[way, turned, pole] : {Case{{2.0, 0.0}, 0.0, {0.46, 0.0}},
                                            {{2.0, 0.0}, 0.8, {0.46, 0.25}},
                                            {{2.0, 0.5}, -0.5, {0.46, -0.25}},
                                            {{2.0, 0.0}, 0.15, {0.46, 0.125}},
                                            {{-2.0, 0.0}, 0.8, {-0.46, -0.25}},
                                            {{0.0, 1.5}, 0.6, {-0.25, 0.35}},
                                            {{0.0, -1.5}, 0.6, {0.25, -0.35}}}) {
        SCOPED_TRACE(std::format("sent {}, {} m, turned by {} rad", way.x, way.y, turned));
        const Point there = turn(way, heading);
        vehicle().pose = {2.0, 1.0, -1.0, 0.0, 0.0, heading};
        node->bumps.clear();
        auto t = tree(std::format(R"(<Move x="{}" y="{}" yaw="{}"/>)", 2.0 + there.x, 1.0 + there.y, heading));
        EXPECT_EQ(stuck(t, 2s), Status::RUNNING);
        vehicle().pose[YAW] = heading + turned;
        EXPECT_EQ(stuck(t, 8s), Status::RUNNING);
        ASSERT_EQ(node->bumps.size(), 1u);
        const Point it = turn(pole, heading + turned);
        EXPECT_NEAR(node->bumps[0].x, 2.0 + it.x, 1e-6);
        EXPECT_NEAR(node->bumps[0].y, 1.0 + it.y, 1e-6);
    }
}

TEST_F(MissionTest, AnObstacleIsAPropAPlaceAndARadius) {
    MissionParameters parameters;
    parameters.obstacles = {"slalom_* -1.5 0.02", "table 0.0 0.72 0.11"};
    const auto solids = parameters.solids();
    ASSERT_EQ(solids.size(), 2u);
    EXPECT_EQ(solids[0].prop, "slalom_*");
    EXPECT_DOUBLE_EQ(solids[0].left, -1.5);
    EXPECT_TRUE(std::isinf(solids[0].top));
    EXPECT_DOUBLE_EQ(solids[1].top, 0.11);
    for (const char *wrong :
         {"gate", "gate 1.0", "gate left 0.1", "gate 1.0 -0.1", "gate 1.0 0.1 high", "gate 1.0 0.1 0.2 0.3"}) {
        parameters.obstacles = {wrong};
        EXPECT_THROW(parameters.validate(), std::invalid_argument) << wrong;
    }
    // An empty list, as it reaches a mission process.
    parameters.obstacles = {""};
    EXPECT_NO_THROW(parameters.validate());
    EXPECT_TRUE(parameters.solids().empty());
}

TEST_F(MissionTest, RelativeMoveIsForwardLeftUpFromTheTarget) {
    // Facing odom +y: forward is +y and left is -x.
    vehicle().targets = {0.0, 0.0, -1.0, UNSET, UNSET, M_PI_2};
    vehicle().pose = {5.0, 5.0, -1.0, 0.0, 0.0, M_PI_2};  // drifted: must not matter
    auto t = tree(R"(<Move frame="relative" x="1.0" y="2.0" z="-0.5" yaw="0.5"/>)");
    EXPECT_EQ(arriving(t), Status::SUCCESS);
    EXPECT_NEAR(vehicle().targets[X], -2.0, 1e-9);
    EXPECT_NEAR(vehicle().targets[Y], 1.0, 1e-9);
    EXPECT_DOUBLE_EQ(vehicle().targets[Z], -1.5);
    EXPECT_NEAR(vehicle().targets[YAW], M_PI_2 + 0.5, 1e-9);
}

TEST_F(MissionTest, RelativeMoveStartsFromWhereTheVehicleIsOnAxesWithoutATarget) {
    vehicle().pose = {3.0, 0.5, -1.0, 0.0, 0.0, 0.0};
    auto t = tree(R"(<Move frame="relative" x="1.0"/>)");
    EXPECT_EQ(arriving(t), Status::SUCCESS);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 4.0);
    EXPECT_DOUBLE_EQ(vehicle().targets[Y], 0.5);
}

TEST_F(MissionTest, RelativeUpRaisesAnAltitude) {
    auto t = tree(R"(<Sequence><Move altitude="1.0"/><Move frame="relative" z="0.5"/></Sequence>)");
    EXPECT_EQ(arriving(t), Status::SUCCESS);
    EXPECT_TRUE(sent().altitude);
    EXPECT_DOUBLE_EQ(sent().position[Z], 1.5);
}

TEST_F(MissionTest, StartFrameLooksTowardsTheGate) {
    node->parameters.start_heading = -M_PI_2;  // heads
    auto t = tree(R"(<Move frame="start" x="4.0" y="1.0" yaw="0.0"/>)");
    EXPECT_EQ(arriving(t), Status::SUCCESS);
    EXPECT_NEAR(vehicle().targets[X], 1.0, 1e-9);
    EXPECT_NEAR(vehicle().targets[Y], -4.0, 1e-9);
    EXPECT_NEAR(vehicle().targets[YAW], -M_PI_2, 1e-9);
    node->parameters.start_heading = UNSET;
    auto ahead = tree(R"(<Move frame="start" x="4.0" y="0.0"/>)");
    EXPECT_EQ(arriving(ahead), Status::SUCCESS);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 4.0);
}

TEST_F(MissionTest, MoveTakesOffsetsInThePropsFrame) {
    // Facing through the gate is facing +y: forward is +y, left is -x.
    see(makeProp("gate", 5.0, 2.0, -0.2, M_PI_2));
    auto t = tree(R"(<Move frame="gate" x="-2.5" y="0.74" z="-0.9" yaw="0.0"/>)");
    EXPECT_EQ(stuck(t, 1s), Status::RUNNING);
    EXPECT_NEAR(vehicle().targets[X], 4.26, 1e-9);
    EXPECT_NEAR(vehicle().targets[Y], -0.5, 1e-9);
    EXPECT_NEAR(vehicle().targets[Z], -1.1, 1e-9);
    EXPECT_NEAR(vehicle().targets[YAW], M_PI_2, 1e-9);
    EXPECT_EQ(arriving(t), Status::SUCCESS);
}

TEST_F(MissionTest, UnsetPropAxesKeepWhereTheTargetIsInThePropsFrame) {
    see(makeProp("gate", 5.0, 0.0, -0.2));
    vehicle().targets = {1.0, 0.3, -1.0, UNSET, UNSET, 0.0};
    auto t = tree(R"(<Move frame="gate" x="-1.0"/>)");
    EXPECT_EQ(arriving(t), Status::SUCCESS);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 4.0);
    EXPECT_DOUBLE_EQ(vehicle().targets[Y], 0.3);
    EXPECT_DOUBLE_EQ(vehicle().targets[Z], -1.0);
}

TEST_F(MissionTest, MoveFollowsThePropsEstimate) {
    see(makeProp("gate", 5.0, 0.0, -0.2));
    auto t = tree(R"(<Move frame="gate" x="-1.0" y="0.0"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 4.0);
    see(makeProp("gate", 5.05, 0.0, -0.2));
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 4.0);  // not worth a new target
    arrive();
    see(makeProp("gate", 5.5, 0.3, -0.2));
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);  // the arrival was at the old target
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 4.5);
    EXPECT_DOUBLE_EQ(vehicle().targets[Y], 0.3);
    arrive();
    EXPECT_EQ(t.tickExactlyOnce(), Status::SUCCESS);

    // A precise move follows closer.
    auto precise = tree(R"(<Move frame="gate" x="-1.0" y="0.0" tolerance="0.02"/>)");
    EXPECT_EQ(precise.tickExactlyOnce(), Status::RUNNING);
    see(makeProp("gate", 5.515, 0.3, -0.2));
    EXPECT_EQ(precise.tickExactlyOnce(), Status::RUNNING);
    EXPECT_NEAR(vehicle().targets[X], 4.515, 1e-9);
}

TEST_F(MissionTest, MoveAtAnAltitudeFollowsThePropToo) {
    see(makeProp("table", 5.0, 0.0, -1.35));
    auto t = tree(R"(<Move frame="table" x="0.0" y="0.0" altitude="1.2"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    see(makeProp("table", 5.4, 0.3, -1.35));
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 5.4);
    EXPECT_DOUBLE_EQ(vehicle().targets[Y], 0.3);
    EXPECT_DOUBLE_EQ(sent().position[Z], 1.2);
    EXPECT_TRUE(sent().altitude);
}

TEST_F(MissionTest, MoveFailsWhenTheNameMeansAnotherObject) {
    see(makeProp("gate", 5.0, 0.0, -0.2, 0.0, 0));  // on the map
    auto t = tree(R"(<Move frame="gate" x="-1.0" y="0.0"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    see(makeProp("gate", 6.8, 0.5, -0.2, 0.0, 3, 7));  // the same one, seen at last
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 5.8);
    see(makeProp("gate", 6.9, 0.5, -0.2, 0.0, 3, 8));  // tracked anew, in the same place
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    see(makeProp("gate", 6.9, 11.0, -0.2, 0.0, 9, 9));  // the next course's
    EXPECT_EQ(t.tickExactlyOnce(), Status::FAILURE);
    EXPECT_EQ(sent().mode[X], SetpointMsg::HOLD);
}

TEST_F(MissionTest, PreciseMoveFailsWhenThePropJumps) {
    see(makeProp("bin_SURVEY_1", 5.0, 0.0, -1.5));
    auto t = tree(R"(<Move frame="bin_SURVEY_1" x="0.0" y="0.0" max_shift="0.4"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    see(makeProp("bin_SURVEY_1", 5.3, 0.0, -1.5));
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    see(makeProp("bin_SURVEY_1", 5.6, 0.0, -1.5));  // since it started, not since the last tick
    EXPECT_EQ(t.tickExactlyOnce(), Status::FAILURE);
}

TEST_F(MissionTest, MoveGoesOnToWhereItWasSeenRatherThanMapped) {
    see(makeProp("bin_SURVEY_1", 5.0, 0.0, -1.5));
    auto t = tree(R"(<Move frame="bin_SURVEY_1" x="0.0" y="0.0" max_shift="0.4"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    for (const double mapped : {5.3, 6.0}) {  // lost from sight
        see(makeProp("bin_SURVEY_1", mapped, 0.0, -1.5, 0.0, 0));
        EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
        EXPECT_DOUBLE_EQ(vehicle().targets[X], 5.0);
    }
    see(makeProp("bin_SURVEY_1", 5.2, 0.0, -1.5, 0.0, 5, 2));  // and seen again
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    EXPECT_DOUBLE_EQ(vehicle().targets[X], 5.2);
}

TEST_F(MissionTest, MoveBringsAToolToTheTarget) {
    // Facing +y, the dropper is behind and to the left: at -y and -x of the vehicle.
    vehicle().pose[YAW] = M_PI_2;
    see(makeProp("bin_SURVEY_1", 5.0, 2.0, -1.4));
    auto t = tree(R"(<Move frame="bin_SURVEY_1" tool="dropper_0_link" x="0.0" y="0.0" z="0.35"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    EXPECT_NEAR(vehicle().targets[X], 5.0 + 0.193, 1e-9);
    EXPECT_NEAR(vehicle().targets[Y], 2.0 + 0.3575, 1e-9);
    EXPECT_NEAR(vehicle().targets[Z], -1.4 + 0.35 + 0.115, 1e-9);
    EXPECT_EQ(sent().mode[YAW], SetpointMsg::KEEP);
    // With a heading of its own, from that.
    auto turned = tree(R"(<Move frame="bin_SURVEY_1" tool="dropper_0_link" x="0.0" y="0.0" yaw="0.0"/>)");
    EXPECT_EQ(turned.tickExactlyOnce(), Status::RUNNING);
    EXPECT_NEAR(vehicle().targets[X], 5.0 + 0.3575, 1e-9);
    EXPECT_NEAR(vehicle().targets[Y], 2.0 - 0.193, 1e-9);
    // And an axis left out keeps the tool where it was along it.
    auto across = tree(R"(<Move frame="bin_SURVEY_1" tool="dropper_0_link" y="1.0"/>)");
    EXPECT_EQ(across.tickExactlyOnce(), Status::RUNNING);
    EXPECT_NEAR(vehicle().targets[X], 5.0 + 0.3575, 1e-9);
    EXPECT_NEAR(vehicle().targets[Y], 3.0 - 0.193, 1e-9);
}

TEST_F(MissionTest, MoveSettles) {
    auto t = tree(R"(<Move x="1.0" y="0.0" tolerance="0.05" settle_msec="1000"/>)");
    vehicle().velocity = {0.1, 0.0, 0.0};
    EXPECT_EQ(arriving(t, 3s), Status::RUNNING);  // there, but still moving
    vehicle().velocity = {0.01, 0.0, 0.0};
    EXPECT_EQ(arriving(t, 500ms), Status::RUNNING);
    vehicle().onError(report(0.08));  // out again: from the beginning
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    EXPECT_EQ(arriving(t, 800ms), Status::RUNNING);
    EXPECT_EQ(arriving(t, 500ms), Status::SUCCESS);
}

TEST_F(MissionTest, MoveSettlesAnewAfterANewTarget) {
    see(makeProp("gate", 5.0, 0.0, -0.2));
    auto t = tree(R"(<Move frame="gate" x="0.0" y="0.0" tolerance="0.05" settle_msec="1000"/>)");
    EXPECT_EQ(arriving(t, 900ms), Status::RUNNING);
    see(makeProp("gate", 5.1, 0.0, -0.2));
    EXPECT_EQ(arriving(t, 800ms), Status::RUNNING);
    EXPECT_EQ(arriving(t, 600ms), Status::SUCCESS);
}

TEST_F(MissionTest, NearEnoughWillDoWhenTimeRunsOut) {
    const char *body = R"(<Move x="1.0" y="0.0" tolerance="0.05" timeout_msec="3000" loose_tolerance="0.12"/>)";
    auto near = tree(body);
    EXPECT_EQ(stuck(near, 5s, 0.1), Status::SUCCESS);
    auto far = tree(body);
    EXPECT_EQ(stuck(far, 5s, 0.2), Status::FAILURE);
}

TEST_F(MissionTest, MoveWaitsForTheDvlButNotForEver) {
    auto t = tree(R"(<Move x="3.0" y="0.0" timeout_msec="10000"/>)");
    const auto guessing = [this] {
        auto error = report();  // there, by a guess
        error.xy_measured = false;
        vehicle().onError(error);
    };
    EXPECT_EQ(run(t, guessing, 5s), Status::RUNNING);
    EXPECT_EQ(stuck(t, 5s), Status::RUNNING);  // the deadline moved with the outage
    EXPECT_EQ(run(t, guessing, 7s), Status::RUNNING);
    EXPECT_EQ(run(t, guessing, 2s), Status::FAILURE);
    EXPECT_EQ(sent().mode[X], SetpointMsg::HOLD);
    auto blind = tree(R"(<Move x="3.0" y="0.0" blind="true"/>)");
    EXPECT_EQ(run(blind, guessing, 5s), Status::SUCCESS);
}

TEST_F(MissionTest, AimIsWhereTheTubePoints) {
    see(makeProp("opening_SURVEY_large", 5.0, 0.0, -1.2));
    auto t = tree(R"(<Move frame="opening_SURVEY_large" tool="torpedo_0_link" x="-0.7" y="0.0" z="0.0" yaw="0.0"
                           aim="true" tolerance="0.025"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    EXPECT_NEAR(vehicle().targets[X], 5.0 - 0.7 - 0.35, 1e-9);
    EXPECT_NEAR(vehicle().targets[Y], 0.009676, 1e-9);
    EXPECT_NEAR(vehicle().targets[Z], -1.2 + 0.05146, 1e-9);
    // On the spot but turned by 3 degrees: 5 cm to the side at the board, from the middle of the vehicle.
    vehicle().pose = vehicle().targets;
    vehicle().pose[ROLL] = vehicle().pose[PITCH] = 0.0;
    vehicle().pose[YAW] = 0.05;
    vehicle().onError(report(0.0, 0.05));
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    // As far to the side as makes up for it.
    vehicle().pose[Y] -= 1.05 * std::tan(0.05);
    vehicle().onError(report(0.052, 0.05));
    EXPECT_EQ(t.tickExactlyOnce(), Status::SUCCESS);

    // Pitch counts, and time runs out on the board or off it.
    for (const auto &[pitch, status] : {std::pair{0.10, Status::SUCCESS}, {0.20, Status::FAILURE}}) {
        vehicle().pose[YAW] = 0.0;
        vehicle().pose[Y] = 0.009676;
        vehicle().pose[PITCH] = pitch;
        auto loose = tree(R"(<Move frame="opening_SURVEY_large" tool="torpedo_0_link" x="-0.7" y="0.0" z="0.0"
                                   yaw="0.0" aim="true" tolerance="0.025" timeout_msec="2000"
                                   loose_tolerance="0.15"/>)");
        EXPECT_EQ(arriving(loose, 3s), status) << pitch;
    }
}

TEST_F(MissionTest, AimGoesByTheMovesOwnSpotOnThePlane) {
    // A hole in the board, 0.2 m to the left and 0.05 m up.
    see(makeProp("torpedo_board", 5.0, 0.0, -1.2));
    auto t = tree(R"(<Move frame="torpedo_board" tool="torpedo_1_link" x="-0.7" y="0.2" z="0.05" yaw="0.0" aim="true"
                           tolerance="0.025"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    vehicle().pose = vehicle().targets;
    vehicle().pose[ROLL] = vehicle().pose[PITCH] = 0.0;
    arrive();
    EXPECT_EQ(t.tickExactlyOnce(), Status::SUCCESS);
}

TEST_F(MissionTest, MoveLooksWhereItGoes) {
    see(makeProp("octagon", 3.0, 3.0, 0.0, 1.0));
    auto t = tree(R"(<Move frame="octagon" x="0.0" y="0.0" face="true"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    EXPECT_NEAR(vehicle().targets[YAW], M_PI_4, 1e-9);
    // Close by, a correction to the side does not turn it.
    vehicle().pose[X] = vehicle().pose[Y] = 2.9;
    see(makeProp("octagon", 3.0, 2.5, 0.0, 1.0));
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    EXPECT_NEAR(vehicle().targets[Y], 2.5, 1e-9);
    EXPECT_NEAR(vehicle().targets[YAW], M_PI_4, 1e-9);
}

// The other motions

TEST_F(MissionTest, VelocityStreamsUntilHaltedThenHolds) {
    auto t = tree(R"(<Velocity x="0.25" z="-0.1"/>)");
    EXPECT_EQ(stuck(t, 600ms), Status::RUNNING);
    EXPECT_EQ(sent().mode[X], SetpointMsg::VELOCITY);
    EXPECT_GT(sent().header.stamp.nanosec + sent().header.stamp.sec, 0u);
    const std::uint64_t streamed = sent().id;
    EXPECT_EQ(stuck(t, 400ms), Status::RUNNING);
    EXPECT_GT(sent().id, streamed);  // resent before STREAM_TIMEOUT
    t.haltTree();
    EXPECT_EQ(sent().mode[X], SetpointMsg::HOLD);
    EXPECT_EQ(sent().mode[Z], SetpointMsg::HOLD);
    EXPECT_EQ(sent().mode[YAW], SetpointMsg::KEEP);
}

TEST_F(MissionTest, VelocityForADurationThenHolds) {
    auto t = tree(R"(<Sequence><Script code="ms := 500"/><Velocity y="0.25" duration_msec="{ms}"/></Sequence>)");
    EXPECT_EQ(stuck(t), Status::SUCCESS);
    EXPECT_EQ(sent().mode[Y], SetpointMsg::HOLD);
}

TEST_F(MissionTest, SpinHandsOverToTheFinalHeading) {
    vehicle().targets[YAW] = 0.3;
    auto t = tree(R"(<Spin yaw="-6.2831853"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    EXPECT_EQ(sent().mode[YAW], SetpointMsg::VELOCITY);
    EXPECT_LT(sent().velocity[YAW], 0.0);
    EXPECT_EQ(simulate(t), Status::SUCCESS);
    EXPECT_EQ(sent().mode[YAW], SetpointMsg::POSITION);
    EXPECT_NEAR(sent().position[YAW], 0.3, 1e-6);
}

TEST_F(MissionTest, WholeTurnsUndoTheOnesBefore) {
    double felt = 0.0;
    const auto feel = [&] {
        nav_msgs::msg::Odometry odometry;
        odometry.pose.pose.position.z = -1.0;
        odometry.pose.pose.orientation.z = std::sin(vehicle().pose[YAW] / 2.0);
        odometry.pose.pose.orientation.w = std::cos(vehicle().pose[YAW] / 2.0);
        vehicle().pose[YAW] = felt;
        vehicle().onOdometry(odometry);
        felt = vehicle().pose[YAW];
    };
    // How far it turns to the left.
    const auto spin = [&](const std::string &yaw) {
        const double before = vehicle().turned();
        auto t = tree("<Spin rate=\"1.0\" yaw=\"" + yaw + "\"/>");
        const auto step = [&] {
            turn();
            feel();
            arrive();
        };
        EXPECT_EQ(run(t, step), Status::SUCCESS) << yaw;
        return std::round((vehicle().turned() - before) * 100.0) / 100.0;
    };
    feel();
    EXPECT_NEAR(spin("13.3518"), 13.35, 0.02) << "two turns and an eighth go as they are given";
    EXPECT_NEAR(spin("-0.7854"), -0.79, 0.02);
    EXPECT_NEAR(spin("6.2831853"), -6.28, 0.02);
    EXPECT_NEAR(spin("6.2831853"), -6.28, 0.02);
    EXPECT_NEAR(spin("6.2832"), 6.28, 0.02) << "none is left to undo";
    EXPECT_NEAR(spin("6.2832"), -6.28, 0.02);
    EXPECT_NEAR(spin("-12.5664"), -12.57, 0.02);
    EXPECT_NEAR(spin("-12.5664"), 12.57, 0.02);
    // A new run counts anew, wherever it is headed then.
    vehicle().onNewRun();
    vehicle().pose[YAW] = 1.0;
    feel();
    EXPECT_EQ(vehicle().turned(), 0.0);
}

TEST_F(MissionTest, SpinKeepsItsRateUntilItHasToBrake) {
    // At sub_control's full rate nothing that comes into view would be recognized.
    for (const auto &[rate, before] : {std::pair{0.5, 0.36}, {1.0, 0.83}}) {
        auto t = tree(std::format(R"(<Spin yaw="3.0" rate="{}"/>)", rate));
        const double start = vehicle().pose[YAW];
        double turned = 0.0;
        const auto step = [&] {
            const bool at_its_rate = sent().mode[YAW] == SetpointMsg::VELOCITY;
            turn();
            arrive();
            turned = at_its_rate ? normalizeAngle(vehicle().pose[YAW] - start) : turned;
        };
        EXPECT_EQ(run(t, step), Status::SUCCESS);
        EXPECT_NEAR(3.0 - turned, before, 0.051) << rate;
    }
}

TEST_F(MissionTest, SpinThatCannotTurnFailsHolding) {
    auto t = tree(R"(<Spin/>)");
    const double started = clock->seconds();
    EXPECT_EQ(stuck(t), Status::FAILURE);
    EXPECT_NEAR(clock->seconds() - started, 8.0, 0.5);
    EXPECT_EQ(sent().mode[YAW], SetpointMsg::HOLD);
}

TEST_F(MissionTest, SpinAndMoveShareTheVehicle) {
    auto t = tree(R"(<Parallel success_count="2" failure_count="1">
                       <Move x="2.0" y="0.0" z="-1.1"/><Spin yaw="12.5664" rate="1.0"/></Parallel>)");
    int ticks = 0;
    // The move takes a while: the turn's commands must not read as its arrival, nor its end stop the turn.
    EXPECT_EQ(run(t,
                  [&] {
                      turn();
                      vehicle().onError(report(++ticks < 50 ? 3.0 - ticks * 0.05 : 0.0));
                  }),
              Status::SUCCESS);
    EXPECT_GT(ticks, 200);
    EXPECT_NEAR(vehicle().targets[X], 2.0, 1e-9);

    // Halting one leaves the other's axes alone.
    auto halted = tree(R"(<Parallel success_count="1" failure_count="1">
                            <Move x="3.0" y="0.0"/><Spin yaw="12.5664"/></Parallel>)");
    EXPECT_EQ(arriving(halted), Status::SUCCESS);
    EXPECT_EQ(sent().mode[YAW], SetpointMsg::HOLD);
    EXPECT_EQ(sent().mode[X], SetpointMsg::KEEP);
    EXPECT_NEAR(vehicle().targets[X], 3.0, 1e-9);
}

TEST_F(MissionTest, SpiralGoesOutwardsUntilItsTimeIsUp) {
    vehicle().pose = {1.0, 1.0, -0.65, 0.0, 0.0, M_PI_2};
    auto t = tree(R"(<Spiral spacing="0.5" timeout_msec="4000"/>)");
    std::vector<std::pair<double, double>> corners;
    EXPECT_EQ(run(t,
                  [&] {
                      if (corners.empty() || corners.back() != std::pair{sent().position[X], sent().position[Y]}) {
                          corners.emplace_back(sent().position[X], sent().position[Y]);
                      }
                      arrive();
                  }),
              Status::FAILURE);
    // Facing +y: forward 1, left 1, back 2, right 2.
    const std::vector<std::pair<double, double>> expected = {
        {1.0, 1.5}, {0.5, 1.5}, {0.5, 0.5}, {1.5, 0.5}, {1.5, 2.0}};
    ASSERT_GT(corners.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(corners[i].first, expected[i].first, 1e-9) << i;
        EXPECT_NEAR(corners[i].second, expected[i].second, 1e-9) << i;
    }
    EXPECT_EQ(sent().mode[X], SetpointMsg::HOLD);
}

TEST_F(MissionTest, SpiralStaysOverWhatMayBeThere) {
    auto t = tree(R"(<Spiral spacing="0.7" over="maybe_bin" tool="down_camera_link" timeout_msec="60000"/>)");
    const auto at = [&] { return Point{sent().position[X], sent().position[Y]}; };
    const auto taken_up = [&] { vehicle().onError(report(2.0)); };  // and on the way
    EXPECT_EQ(run(t, taken_up, 1s), Status::RUNNING);
    const Point corner = at();
    EXPECT_NEAR(corner.x, 0.7, 1e-9);
    // Seen once: the camera goes over it, and stays for a while.
    see(makeProp("maybe_bin", 0.3, 0.5, -1.7, 0.0, 1, 7));
    EXPECT_EQ(run(t, taken_up, 5s), Status::RUNNING);
    EXPECT_NEAR(at().x, 0.3 + 0.22841, 1e-6);
    EXPECT_NEAR(at().y, 0.5 - 0.078914, 1e-6);
    // Longer, if it is seen again.
    see(makeProp("maybe_bin", 0.3, 0.6, -1.7, 0.0, 2, 7));
    EXPECT_EQ(run(t, taken_up, 8s), Status::RUNNING);
    EXPECT_NEAR(at().y, 0.6 - 0.078914, 1e-6);
    // And else on to where it was going.
    EXPECT_EQ(run(t, taken_up, 2s), Status::RUNNING);
    EXPECT_NEAR(distance(at(), corner), 0.0, 1e-9);
    // Another one may be right.
    see(makeProp("maybe_bin", -0.4, 0.0, -1.7, 0.0, 1, 8));
    EXPECT_EQ(run(t, taken_up, 1s), Status::RUNNING);
    EXPECT_NEAR(at().x, -0.4 + 0.22841, 1e-6);
    // sub_vision has given it up.
    see(std::vector<Prop>{});
    EXPECT_EQ(run(t, taken_up, 1s), Status::RUNNING);
    EXPECT_NEAR(distance(at(), corner), 0.0, 1e-9);
}

TEST_F(MissionTest, StopAndSavePose) {
    vehicle().targets = {1.0, 2.0, -1.0, UNSET, UNSET, 0.5};
    auto t = tree(R"(<Sequence><SavePose yaw="{@entry_yaw}"/><Stop/></Sequence>)");
    EXPECT_EQ(stuck(t), Status::SUCCESS);
    EXPECT_DOUBLE_EQ(t.rootBlackboard()->get<double>("entry_yaw"), 0.5);
    for (const std::size_t axis : {X, Y, Z, YAW}) {
        EXPECT_EQ(sent().mode[axis], SetpointMsg::HOLD);
    }
}

// The surface

TEST_F(MissionTest, SurfaceRisesUntilTheWaterEnds) {
    see(makeProp("octagon", 0.3, 0.0, 0.0));
    vehicle().pose[Z] = -0.95;
    auto t = tree(R"(<Surface hold_msec="3000"/>)");
    double up_for = 0.0;
    EXPECT_EQ(run(t,
                  [&] {
                      EXPECT_TRUE(sent().surfacing);
                      double &z = vehicle().pose[Z];
                      z = std::min(z + 0.0075, -0.31);  // 0.15 m/s, afloat at -0.31
                      up_for += z >= -0.31 ? 0.05 : 0.0;
                  }),
              Status::SUCCESS);
    EXPECT_NEAR(up_for, 5.0, 0.5);  // two to be sure of it, and the hold
    // Nothing to reach for up there: that would take the thrust that turns it.
    EXPECT_EQ(sent().mode[Z], SetpointMsg::EFFORT);
    EXPECT_GT(sent().effort[Z], 0.0);
    EXPECT_LT(sent().effort[Z], 60.0);
    EXPECT_TRUE(vehicle().surfacing());
    vehicle().moveTo({UNSET, UNSET, UNSET, UNSET, UNSET, 1.0});
    EXPECT_EQ(sent().mode[Z], SetpointMsg::KEEP);
    vehicle().resend();  // to a sub_control that has come back
    EXPECT_EQ(sent().mode[Z], SetpointMsg::EFFORT);
    EXPECT_GT(sent().effort[Z], 0.0);
    EXPECT_TRUE(sent().surfacing);
    vehicle().moveTo({UNSET, UNSET, -0.95, UNSET, UNSET, UNSET});
    vehicle().resend();
    EXPECT_EQ(sent().mode[Z], SetpointMsg::POSITION);
    EXPECT_DOUBLE_EQ(sent().position[Z], -0.95);
}

TEST_F(MissionTest, SurfaceOnlyInsideTheOctagon) {
    auto unknown = tree(R"(<Surface/>)");
    EXPECT_EQ(unknown.tickExactlyOnce(), Status::FAILURE);
    see(makeProp("octagon", 0.9, 0.0, 0.0));
    auto beside = tree(R"(<Surface/>)");
    EXPECT_EQ(beside.tickExactlyOnce(), Status::FAILURE);
    EXPECT_EQ(sent().id, 0u);
    see(makeProp("octagon", 0.0, 0.0, 0.0, 0.0, 0));
    auto mapped = tree(R"(<Surface/>)");
    EXPECT_EQ(mapped.tickExactlyOnce(), Status::RUNNING);
    // Drifting out on the way up.
    vehicle().pose[X] = 1.1;
    EXPECT_EQ(mapped.tickExactlyOnce(), Status::FAILURE);
    EXPECT_FALSE(sent().surfacing);
    EXPECT_DOUBLE_EQ(sent().position[Z], -0.55);
    // Another season's may be wider.
    node->parameters.sizes.push_back("octagon_radius 1.9");
    auto wider = tree(R"(<Surface/>)");
    EXPECT_EQ(wider.tickExactlyOnce(), Status::RUNNING);
    vehicle().pose[X] = 1.6;
    EXPECT_EQ(wider.tickExactlyOnce(), Status::FAILURE);
    auto anywhere = tree(R"(<Surface anywhere="true"/>)");
    EXPECT_EQ(anywhere.tickExactlyOnce(), Status::RUNNING);
}

TEST_F(MissionTest, SurfaceGivesUpUnderSomething) {
    vehicle().pose[Z] = -0.8;
    auto t = tree(R"(<Surface anywhere="true"/>)");
    EXPECT_EQ(stuck(t, 20s), Status::FAILURE);
    EXPECT_EQ(sent().mode[Z], SetpointMsg::HOLD);
}

// Props

TEST_F(MissionTest, WaitForPropWaitsForEnoughSightings) {
    auto t = tree(R"(<WaitForProp prop="gate" min_seen="5"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    see(makeProp("gate", 5.0, 0.0, -0.2, 0.0, 4));
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    see(makeProp("gate", 5.0, 0.0, -0.2, 0.0, 5));
    EXPECT_EQ(t.tickExactlyOnce(), Status::SUCCESS);
}

TEST_F(MissionTest, WaitForPropGivesUp) {
    see(makeProp("buoy", 5.0, 0.0, -0.2));
    auto t = tree(R"(<WaitForProp prop="gate" timeout_msec="1000"/>)");
    EXPECT_EQ(stuck(t, 2s), Status::FAILURE);
}

TEST_F(MissionTest, WaitForPropCanAskForFreshSightings) {
    see(makeProp("torpedo_board", 5.0, 0.0, -1.2, 0.0, 200));
    auto t = tree(R"(<WaitForProp prop="torpedo_board" fresh="10"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    see(makeProp("torpedo_board", 5.0, 0.0, -1.2, 0.0, 209));
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    see(makeProp("torpedo_board", 5.0, 0.0, -1.2, 0.0, 9, 2));  // another track counts from nothing
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    see(makeProp("torpedo_board", 5.0, 0.0, -1.2, 0.0, 10, 2));
    EXPECT_EQ(t.tickExactlyOnce(), Status::SUCCESS);
    // The count of a crate that was only seen beside others falls once it is seen itself.
    see(makeProp("bin_SURVEY_2", 5.0, 0.0, -1.2, 0.0, 200));
    auto crate = tree(R"(<WaitForProp prop="bin_SURVEY_2" fresh="3"/>)");
    EXPECT_EQ(crate.tickExactlyOnce(), Status::RUNNING);
    see(makeProp("bin_SURVEY_2", 5.0, 0.0, -1.2, 0.0, 6));
    EXPECT_EQ(crate.tickExactlyOnce(), Status::RUNNING);
    see(makeProp("bin_SURVEY_2", 5.0, 0.0, -1.2, 0.0, 9));
    EXPECT_EQ(crate.tickExactlyOnce(), Status::SUCCESS);
}

TEST_F(MissionTest, PropSeenTellsSeenFromMapped) {
    Prop octagon = makeProp("octagon", 5.0, 0.0, 0.0, 0.0, 0);
    // 0.6 m across the line it was seen along, 0.1 m along it, and that at 45 degrees.
    octagon.pose.covariance[0] = octagon.pose.covariance[7] = 0.185;
    octagon.pose.covariance[1] = octagon.pose.covariance[6] = 0.175;
    see({octagon, makeProp("slalom_1", -2.0, 0.0, -1.2), makeProp("slalom_2", 6.0, 0.0, -1.2, 0.0, 0),
         makeProp("slalom_3", 3.0, 4.0, -1.2)});
    const auto ask = [&](const std::string &ports) {
        auto t = tree("<PropSeen " + ports + "/>");
        return t.tickExactlyOnce() == Status::SUCCESS;
    };
    EXPECT_FALSE(ask(R"(prop="octagon")"));
    EXPECT_TRUE(ask(R"(prop="octagon" min_seen="0")"));
    EXPECT_FALSE(ask(R"(prop="octagon" min_seen="0" within="4.0")"));
    EXPECT_TRUE(ask(R"(prop="octagon" min_seen="0" max_sigma="0.7")"));
    EXPECT_FALSE(ask(R"(prop="octagon" min_seen="0" max_sigma="0.5")"));
    EXPECT_FALSE(ask(R"(prop="slalom")"));
    EXPECT_TRUE(ask(R"(prop="slalom_*")"));

    const auto found = [&](const std::string &ports) {
        auto t = tree("<PropSeen prop=\"slalom_*\" found=\"{it}\" " + ports + "/>");
        return t.tickExactlyOnce() == Status::SUCCESS ? t.rootBlackboard()->get<std::string>("it") : "";
    };
    EXPECT_EQ(found(""), "slalom_1");                      // the nearest
    EXPECT_EQ(found(R"(ahead="true")"), "slalom_3");       // that is not behind
    EXPECT_EQ(found(R"(ahead="true" within="4.0")"), "");  // nor far off
    vehicle().pose[X] = 2.0;
    EXPECT_EQ(found(R"(ahead="true" min_seen="0")"), "slalom_2");  // the map's word will do
}

TEST_F(MissionTest, PropsOutliveTheVisionProcess) {
    PropSet::Publisher first{};
    PropSet::Publisher second{};
    first[0] = 1;
    second[0] = 2;
    MissionNode::PropArray message;
    message.props = {makeProp("gate", 5.0, 0.0, -0.2), makeProp("path_1", 7.0, 0.0, -1.7),
                     makeProp("octagon", 15.0, 0.0, 0.0, 0.0, 0)};
    node->props_callback(node->vision, message, first);
    // It dropped the path marker itself, and is not sure of something.
    message.props = {makeProp("gate", 5.0, 0.0, -0.2), makeProp("maybe_bin", 9.0, 0.0, -1.7, 0.0, 3)};
    node->props_callback(node->vision, message, first);
    EXPECT_EQ(node->prop("path_1"), nullptr);
    EXPECT_EQ(node->prop("octagon"), nullptr);
    // Back after a crash it knows only the map.
    message.props = {makeProp("gate", 5.5, 0.0, -0.2, 0.0, 0)};
    node->props_callback(node->vision, message, second);
    ASSERT_NE(node->prop("gate", 5), nullptr);
    EXPECT_DOUBLE_EQ(node->prop("gate")->pose.pose.position.x, 5.0);
    EXPECT_EQ(node->prop("maybe_bin"), nullptr);
    message.props = {makeProp("gate", 5.1, 0.0, -0.2, 0.0, 2)};
    node->props_callback(node->vision, message, second);
    EXPECT_DOUBLE_EQ(node->prop("gate")->pose.pose.position.x, 5.1);
    message.props.clear();
    node->props_callback(node->vision, message, second);
    EXPECT_EQ(node->prop("gate"), nullptr);
}

TEST_F(MissionTest, VisionComesBeforeAcoustics) {
    MissionNode::PropArray heard;
    heard.props = {makeProp("pinger", 4.0, 0.0, -2.1), makeProp("octagon", 9.0, 9.0, 0.0)};
    node->props_callback(node->acoustics, heard);
    see(makeProp("octagon", 5.0, 0.0, 0.0));
    EXPECT_DOUBLE_EQ(node->prop("octagon")->pose.pose.position.x, 5.0);
    EXPECT_DOUBLE_EQ(node->prop("pinger")->pose.pose.position.x, 4.0);
}

TEST_F(MissionTest, ChooseGateLaneTakesTheRolesSide) {
    node->parameters.sizes[0] = "gate_lane 0.8";
    for (const auto &[role, side] : {std::pair{"SURVEY", 1.0}, std::pair{"SEARCH", -1.0}}) {
        for (const std::string panel : {"left_panel", "right_panel"}) {  // either will do
            node->parameters.role = role;
            Prop gate = makeProp("gate", 5.0, 0.0, -0.2);
            see(gate);
            auto t = tree(R"(<ChooseGateLane y="{lane}" side="{@side}"/>)");
            EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
            addLabel(gate, "layout", "SEARCH");
            addLabel(gate, panel, panel == "left_panel" ? "SURVEY" : "SEARCH");
            see(gate);
            EXPECT_EQ(t.tickExactlyOnce(), Status::SUCCESS);
            EXPECT_DOUBLE_EQ(t.rootBlackboard()->get<double>("lane"), side * 0.8) << role << panel;
            EXPECT_DOUBLE_EQ(t.rootBlackboard()->get<double>("side"), side) << role << panel;
        }
    }
}

TEST_F(MissionTest, ChooseGateLaneGoesByWhatTheCrewSaidIfThePanelsAreNotRead) {
    node->parameters.sizes[0] = "gate_lane 0.8";
    for (const auto &[left, role, side] : {std::tuple{"SURVEY", "SURVEY", 1.0},
                                           {"SURVEY", "SEARCH", -1.0},
                                           {"SEARCH", "SEARCH", 1.0},
                                           {"", "SURVEY", 1.0},
                                           {"", "SEARCH", 1.0}}) {
        node->parameters.left_role = left;
        node->parameters.role = role;
        Prop gate = makeProp("gate", 5.0, 0.0, -0.2);
        see(gate);
        auto t = tree(R"(<ChooseGateLane y="{lane}" side="{@side}" timeout_msec="1000"/>)");
        EXPECT_EQ(stuck(t, 900ms), Status::RUNNING) << "sight comes first";
        EXPECT_EQ(stuck(t, 200ms), Status::SUCCESS);
        EXPECT_DOUBLE_EQ(t.rootBlackboard()->get<double>("lane"), side * 0.8) << left << role;
        EXPECT_DOUBLE_EQ(t.rootBlackboard()->get<double>("side"), side) << left << role;
        addLabel(gate, "right_panel", role);  // whatever the crew said
        see(gate);
        auto read = tree(R"(<ChooseGateLane y="{lane}" side="{@side}"/>)");
        EXPECT_EQ(read.tickExactlyOnce(), Status::SUCCESS);
        EXPECT_DOUBLE_EQ(read.rootBlackboard()->get<double>("side"), -1.0) << left << role;
    }
}

TEST_F(MissionTest, TheCourseMapMaySayWhosePicturesHangOnTheLeft) {
    Prop gate = makeProp("gate", 5.0, 0.0, -0.2);
    gate.times_seen = 0;
    addLabel(gate, "left_role", "SEARCH");
    see(gate);
    for (const auto &[crew, side] : {std::pair{"", -1.0}, std::pair{"SURVEY", 1.0}}) {
        node->parameters.left_role = crew;  // which has looked since
        auto t = tree(R"(<Sequence><ChooseGateLane y="{lane}" side="{@side}" timeout_msec="0"/></Sequence>)");
        EXPECT_EQ(stuck(t, 100ms), Status::SUCCESS);
        EXPECT_DOUBLE_EQ(t.rootBlackboard()->get<double>("side"), side) << crew;
    }
}

TEST_F(MissionTest, WhatWasReadOffTheGateGoesBeforeAnybodysWord) {
    Prop gate = makeProp("gate", 5.0, 0.0, -0.2);
    see(gate);
    EXPECT_EQ(node->leftRole(), "");
    addLabel(gate, "left_role", "SURVEY");  // by the course map
    see(gate);
    EXPECT_EQ(node->leftRole(), "SURVEY");
    node->parameters.left_role = "SEARCH";
    EXPECT_EQ(node->leftRole(), "SEARCH");
    for (const auto &[panel, says, left] : {std::tuple{"left_panel", "SURVEY", "SURVEY"},
                                            {"right_panel", "SEARCH", "SURVEY"},
                                            {"right_panel", "SURVEY", "SEARCH"},
                                            {"left_panel", "a fish", "SEARCH"}}) {
        Prop read = gate;
        addLabel(read, panel, says);
        see(read);
        EXPECT_EQ(node->leftRole(), left) << panel << says;
    }
}

TEST_F(MissionTest, ReadLabelWritesWhatItSays) {
    Prop gate = makeProp("gate", 5.0, 0.0, -0.2);
    see(gate);
    auto t = tree(R"(<ReadLabel prop="gate" label="left_panel" value="{@role}" timeout_msec="2000"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    addLabel(gate, "left_panel", "SEARCH");
    see(gate);
    EXPECT_EQ(t.tickExactlyOnce(), Status::SUCCESS);
    EXPECT_EQ(t.rootBlackboard()->get<std::string>("role"), "SEARCH");
    auto other = tree(R"(<ReadLabel prop="gate" label="right_panel" value="{@role}"/>)");
    EXPECT_EQ(other.tickExactlyOnce(), Status::FAILURE);
}

TEST_F(MissionTest, NearestPropNeedsAPingerThatWasHeard) {
    see({makeProp("torpedo_board", 10.0, 0.0, -1.2, 0.0, 0), makeProp("octagon", 14.0, 5.0, 0.0)});
    const auto ask = [&](const std::string &among) {
        auto t = tree("<NearestProp to=\"pinger\" among=\"" + among + "\" prop=\"{it}\"/>");
        return t.tickExactlyOnce() == Status::SUCCESS ? t.rootBlackboard()->get<std::string>("it") : "";
    };
    EXPECT_EQ(ask("torpedo_board;octagon"), "");
    MissionNode::PropArray heard;
    heard.props = {makeProp("pinger", 13.5, 4.0, -2.1, 0.0, 0)};
    node->props_callback(node->acoustics, heard);
    EXPECT_EQ(ask("torpedo_board;octagon"), "");
    heard.props = {makeProp("pinger", 13.5, 4.0, -2.1)};
    node->props_callback(node->acoustics, heard);
    EXPECT_EQ(ask("torpedo_board;octagon"), "octagon");
    EXPECT_EQ(ask("torpedo_board;table"), "") << "not next to it";
    // Its bearings know better than its position.
    addLabel(heard.props[0], "at", "torpedo_board");
    node->props_callback(node->acoustics, heard);
    EXPECT_EQ(ask("octagon;torpedo_board"), "torpedo_board");
}

TEST_F(MissionTest, WhichLaneItWasIsAskedUntilThatIsClear) {
    // Through the left one, which is SURVEY's, as it was sent. By the board it may have been either; the first crate,
    // which the map is much surer of the gate by, says that it was the right one.
    node->parameters.left_role = "SURVEY";
    node->way = {{0.0, 0.0}, {8.0, 0.0}};
    const auto gate = [&](const double left, const double sigma) {
        Prop prop = makeProp("gate", 5.0, left, -0.3, 0.0, 0);
        prop.pose.covariance[0] = prop.pose.covariance[7] = sigma * sigma;
        see(prop);
    };
    gate(0.2, 1.3);
    auto t = tree(R"(<Sequence>
                       <Script code="@passed_unseen := 2; @side := 1; @role := 'SURVEY'"/>
                       <SubTree ID="RoleByTheLane"/>
                       <Script code="at_first := @role; open := @passed_unseen"/>
                       <Wait msec="1000"/>
                       <SubTree ID="RoleByTheLane"/>
                       <Script code="then := @role; closed := @passed_unseen; side := @side"/>
                     </Sequence>)");
    EXPECT_EQ(run(t, [&] { gate(0.6, 0.3); }), Status::SUCCESS);
    const auto told = [&](const char *key) { return t.rootBlackboard()->get<std::string>(key); };
    EXPECT_EQ(told("at_first"), "SURVEY");
    EXPECT_EQ(told("then"), "SEARCH");
    const auto number = [&](const char *key) { return t.rootBlackboard()->get<double>(key); };
    EXPECT_EQ(number("open"), 2.0);
    EXPECT_EQ(number("closed"), 0.0);
    EXPECT_EQ(number("side"), -1.0);
}

TEST_F(MissionTest, LocateGivesAPlaceInAPropsFrame) {
    see({makeProp("slalom_1", 5.0, 2.0, -1.2, M_PI_2), makeProp("gate", 5.0, 0.0, -0.2)});
    auto t = tree(R"(<Sequence><Locate prop="gate" frame="slalom_1" x="{gx}" y="{gy}"/>
                       <Locate frame="slalom_1" x="{vx}" y="{vy}"/></Sequence>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::SUCCESS);
    const auto at = [&](const char *key) { return t.rootBlackboard()->get<double>(key); };
    EXPECT_NEAR(at("gx"), -2.0, 1e-9);
    EXPECT_NEAR(at("gy"), 0.0, 1e-9);
    EXPECT_NEAR(at("vx"), -2.0, 1e-9);
    EXPECT_NEAR(at("vy"), 5.0, 1e-9);
    // The start is where the run began, wherever the vehicle is by now.
    vehicle().pose[X] = 3.0;
    auto start = tree(R"(<Locate prop="start" frame="slalom_1" x="{vx}" y="{vy}"/>)");
    EXPECT_EQ(start.tickExactlyOnce(), Status::SUCCESS);
    EXPECT_NEAR(start.rootBlackboard()->get<double>("vx"), -2.0, 1e-9);
    EXPECT_NEAR(start.rootBlackboard()->get<double>("vy"), 5.0, 1e-9);
    auto unknown = tree(R"(<Locate prop="table" frame="slalom_1" x="{gx}" y="{gy}"/>)");
    EXPECT_EQ(unknown.tickExactlyOnce(), Status::FAILURE);
}

TEST_F(MissionTest, TheLaneTakenIsByWhereTheGateIsKnownToBeNow) {
    struct Odds {
        double left, through, x, y;
    };
    // Past where it should be, back the same way, and once more 2.3 m to the right.
    std::vector<Point> way = {{0.0, 0.0}, {3.0, 0.3}, {6.0, 0.3}, {3.0, 0.3}, {3.0, -2.0}, {6.0, -2.0}}, bumps;
    std::vector<Point> poles;  // that have been seen
    node->parameters.obstacles = {"gate 1.5 0.05", "gate -1.5 0.05", "gate 0.0 0.04", "slalom_* 0.0 0.02"};
    // The gate is at 5 m and `y`, but for `sigma` either way: further to the left when it is further on, if `both` is
    // 1, and further to the right if it is -1. How all of it is turned in odom makes no difference.
    const auto odds = [&](const double y, const double sigma = 0.02, const double both = 0.0) {
        std::vector<Odds> turned;
        for (const double turn : {0.0, 2.0}) {
            const Pose frame{0.0, 0.0, 0.0, 0.0, 0.0, turn};
            const auto inOdom = [&](std::vector<Point> points) {
                for (Point &point : points) {
                    const Pose at = outOf(frame, {point.x, point.y, 0.0, 0.0, 0.0, 0.0});
                    point = {at[X], at[Y]};
                }
                return points;
            };
            node->way = inOdom(way);
            node->bumps = inOdom(bumps);
            const Pose at = outOf(frame, {5.0, y, -0.2, 0.0, 0.0, 0.0});
            Prop gate = makeProp("gate", at[X], at[Y], at[Z], at[YAW], 0);
            gate.pose.covariance[0] = sigma * sigma * (1.0 - both * std::sin(2.0 * turn));
            gate.pose.covariance[7] = sigma * sigma * (1.0 + both * std::sin(2.0 * turn));
            gate.pose.covariance[1] = gate.pose.covariance[6] = sigma * sigma * both * std::cos(2.0 * turn);
            std::vector<Prop> seen = {gate};
            for (const auto &[x, y] : inOdom(poles)) {
                seen.push_back(makeProp("slalom_" + std::to_string(seen.size()), x, y, -1.2));
            }
            see(seen);
            auto t = tree(R"(<LaneTaken left="{left}" through="{through}" x="{x}" y="{y}"/>)");
            EXPECT_EQ(t.tickExactlyOnce(), Status::SUCCESS);
            const auto told = [&](const char *key) { return t.rootBlackboard()->get<double>(key); };
            turned.push_back({told("left"), told("through"), told("x"), told("y")});
        }
        EXPECT_NEAR(turned[0].left, turned[1].left, 1e-6);
        EXPECT_NEAR(turned[0].through, turned[1].through, 1e-6);
        EXPECT_NEAR(turned[0].x, turned[1].x, 1e-6);
        EXPECT_NEAR(turned[0].y, turned[1].y, 1e-6);
        return turned[0];
    };
    EXPECT_GT(odds(0.0).left, 0.99);
    EXPECT_LT(odds(0.7).left, 0.01);
    EXPECT_GT(odds(-2.4).left, 0.99) << "the first time it went by beside it";
    // Both ways led through, by where it is now: the first counts, though the second was nearer to its middle.
    EXPECT_GT(odds(-0.9).left, 0.99);
    EXPECT_GT(odds(0.0).through, 0.99);
    EXPECT_LT(odds(5.0).through, 0.01) << "it went by beside it both times";
    // The less sure the gate's place is, the less sure is all of that. By throwing it about 200,000 times.
    EXPECT_NEAR(odds(0.0, 0.6).left, 0.67, 0.02);
    EXPECT_NEAR(odds(0.3, 0.6).left, 0.50, 0.02);
    EXPECT_NEAR(odds(-0.9, 0.6).left, 0.70, 0.02);
    EXPECT_NEAR(odds(0.0, 0.6).through, 0.95, 0.02);
    EXPECT_NEAR(odds(1.8, 0.6).through, 0.48, 0.02);
    // By sight of what is far away it is known which ways the gate may be off: here it is the last of the way that led
    // through, if it is further on.
    way = {{0.0, 0.0}, {6.0, 0.0}, {6.0, 2.0}, {8.0, 2.0}};
    EXPECT_NEAR(odds(0.0, 2.0, 0.97).through, 0.69, 0.02);
    EXPECT_NEAR(odds(0.0, 2.0, -0.97).through, 0.46, 0.02);
    // So that it is worth trying further on and to the left, or to the right.
    way = {{0.0, 0.0}, {6.5, 0.0}};
    for (const double both : {0.97, -0.97}) {
        const Odds next = odds(0.0, 2.0, both);
        EXPECT_GT(std::fabs(next.x), 1.5);
        EXPECT_GT(std::fabs(next.y), 1.5);
        EXPECT_GT(both * next.x * next.y, 0.0);
    }
    // Known well one way, it is a pass's width beside the last, on either side.
    EXPECT_NEAR(odds(0.0, 0.02).y, 0.0, 0.2);
    const double beside = std::fabs(odds(0.0, 1.5).y);
    EXPECT_GT(beside, 1.8);
    EXPECT_LT(beside, 3.2);
    // Stuck 1 m to the left: that was a leg, most likely the one on that side, so it has been through on the left; and
    // on the right the other one. If it has not, it was on the outside of that leg.
    bumps = {{5.0, 1.0}, {5.1, 1.1}};
    EXPECT_GT(odds(0.0, 1.0).left, 0.7);
    EXPECT_GT(odds(0.0, 1.0).y, 1.8);
    bumps = {{5.0, -1.0}};
    EXPECT_LT(odds(0.0, 1.0).left, 0.3);
    EXPECT_LT(odds(0.0, 1.0).y, -1.8);
    // Stuck close to the middle, and then through on the right of that: it goes under the divider, so it was not that.
    const std::vector<Point> before =
        std::exchange(way, {{0.0, 0.0}, {4.6, 0.3}, {3.0, 0.3}, {3.0, -0.7}, {6.5, -0.7}});
    bumps = {{5.0, 0.3}};
    const double left = odds(0.0, 1.0).left;
    EXPECT_GT(left, 0.6);
    std::erase(node->parameters.obstacles, "gate 0.0 0.04");
    EXPECT_DOUBLE_EQ(odds(0.0, 1.0).left, left);
    way = before;
    // Where nothing of the course stands it says nothing.
    bumps = {{-20.0, 3.0}};
    EXPECT_NEAR(odds(0.0, 1.0).left, 0.5, 0.01);
    // Stuck on the next pass, where nothing of the course is known to stand: that may have been a leg, which the gate
    // is on either side of, or the pool's wall, and then it is on this side of that. So most likely it is to the right.
    way = {{0.0, 0.0}, {6.5, 0.0}, {3.4, 0.0}, {3.4, 2.2}, {6.0, 2.2}};
    bumps = {{6.5, 2.2}};
    EXPECT_LT(odds(0.0, 2.0).y, -1.5);
    // And it is not tried where the vehicle would run into the same thing again.
    for (const double left : {-2.0, 2.0}) {
        way = {{0.0, 0.0}, {6.5, 0.0}, {3.4, 0.0}, {3.4, left}, {4.0, left}};
        bumps = {{4.5, left}};
        EXPECT_GT(std::fabs(odds(0.0, 2.0).y - left), 0.7) << left;
    }
    // Nor so far off that it could lead into the next course.
    way = {{0.0, 0.0}, {6.5, 0.0}, {3.4, 0.0}, {3.4, 3.0}, {6.5, 3.0}, {3.4, 3.0}, {3.4, -3.0}, {6.5, -3.0}};
    bumps.clear();
    const Odds further = odds(0.0, 3.0);
    EXPECT_LT(std::hypot(further.x, further.y), 4.5);
    // A pole that has been seen there explains a bump as well as a leg would.
    way = {{0.0, 0.0}, {6.5, 0.0}};
    bumps = {{5.0, 1.0}};
    const double without = odds(0.0, 1.0).left;
    poles = bumps;
    EXPECT_LT(odds(0.0, 1.0).left, without - 0.1);
}

TEST_F(MissionTest, TreesCanBranchOnTheRole) {
    for (const auto &[role, status] : {std::pair{"SEARCH", Status::SUCCESS}, {"SURVEY", Status::FAILURE}}) {
        node->parameters.role = role;
        auto t = tree(R"(<ScriptCondition code="@role == 'SEARCH'"/>)");
        EXPECT_EQ(t.tickExactlyOnce(), status) << role;
    }
}

TEST_F(MissionTest, TreesHaveTheSeasonsMeasures) {
    const auto measures = node->parameters.measures();
    ASSERT_GT(measures.size(), 10u);
    std::string sum = "0";
    double expected = 0.0;
    for (const auto &[name, size] : measures) {
        sum += " + @" + name;
        expected += size;
    }
    node->parameters.left_role = "SEARCH";
    auto t = tree("<Sequence><Script code=\"sum := " + sum + R"("/>
                   <ScriptCondition code="@left_role == 'SEARCH'"/></Sequence>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::SUCCESS);
    EXPECT_NEAR(t.rootBlackboard()->get<double>("sum"), expected, 1e-9);
}

TEST_F(MissionTest, HasIsWhatIsFitted) {
    node->parameters.capabilities = {"droppers"};
    auto fitted = tree(R"(<Has device="droppers"/>)");
    EXPECT_EQ(fitted.tickExactlyOnce(), Status::SUCCESS);
    auto missing = tree(R"(<Has device="grabber"/>)");
    EXPECT_EQ(missing.tickExactlyOnce(), Status::FAILURE);
}

// Tasks

TEST_F(MissionTest, WaitFollowsTheMissionsClock) {
    auto t = tree(R"(<Wait msec="10000"/>)");
    EXPECT_EQ(stuck(t, 9s), Status::RUNNING);
    MissionClock::pause();
    clock->advance(60s);
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    MissionClock::resume();
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    EXPECT_EQ(stuck(t, 2s), Status::SUCCESS);
}

TEST_F(MissionTest, TaskEndsWhenItsBudgetIsSpent) {
    auto t = tree(R"(<Task name="slalom" budget_sec="20" props="slalom_*;path_1"><Velocity x="0.2"/></Task>)");
    EXPECT_EQ(stuck(t, 19s), Status::RUNNING);
    EXPECT_EQ(node->task("slalom").state, TaskMsg::RUNNING);
    EXPECT_EQ(node->focused, (std::vector<std::string>{"slalom_*", "path_1"}));
    EXPECT_EQ(stuck(t, 2s), Status::FAILURE);
    EXPECT_EQ(node->task("slalom").state, TaskMsg::TIMED_OUT);
    EXPECT_NEAR(node->task("slalom").duration, 20.0, 0.1);
    EXPECT_EQ(sent().mode[X], SetpointMsg::HOLD);
    EXPECT_TRUE(node->focused.empty());
}

TEST_F(MissionTest, TaskIsDoneOnceInARun) {
    auto t = tree(R"(<Sequence>
                       <Task name="a"><Wait msec="1000"/></Task>
                       <ForceSuccess><Task name="b"><AlwaysFailure/></Task></ForceSuccess>
                       <Task name="a"><Script code="again := true"/></Task>
                       <Inverter><Task name="b"><Script code="again := true"/></Task></Inverter>
                     </Sequence>)");
    EXPECT_EQ(stuck(t), Status::SUCCESS);
    EXPECT_EQ(t.rootBlackboard()->getEntry("again"), nullptr);
    EXPECT_EQ(node->progress.tasks.size(), 2u);
    EXPECT_EQ(node->task("a").state, TaskMsg::SUCCEEDED);
    EXPECT_EQ(node->task("b").state, TaskMsg::FAILED);
}

TEST_F(MissionTest, TaskNeedsAName) {
    auto t = tree(R"(<Task><AlwaysSuccess/></Task>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::FAILURE);
    EXPECT_TRUE(node->progress.tasks.empty());
}

TEST_F(MissionTest, TaskSurvivesAnErrorInItsTree) {
    auto t = tree(R"(<Fallback><Task name="torpedoes"><Sequence><Velocity x="0.2" duration_msec="500"/>
                       <Script code="x := @not_set + 1"/></Sequence></Task><AlwaysSuccess/></Fallback>)");
    EXPECT_EQ(stuck(t), Status::SUCCESS);
    EXPECT_EQ(node->task("torpedoes").state, TaskMsg::FAILED);
}

TEST_F(MissionTest, TaskKeepsAReserveForTheOthers) {
    node->parameters.run_time = 200.0;
    node->state = StatusMsg::RUNNING;
    auto t = tree(R"(<Task name="bins" budget_sec="180" reserve_sec="130"><Velocity x="0.2"/></Task>)");
    ASSERT_TRUE(node->time_left() < 200.0);
    node->state = StatusMsg::WAITING;  // time stands still at the start of a run: 200 s left
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    node->parameters.run_time = 129.0;
    EXPECT_EQ(t.tickExactlyOnce(), Status::FAILURE);
    EXPECT_EQ(node->task("bins").state, TaskMsg::TIMED_OUT);
    node->parameters.run_time = 170.0;  // 40 s for a task of 180 is not worth starting
    auto late = tree(R"(<Task name="torpedoes" budget_sec="180" reserve_sec="130"><Velocity x="0.2"/></Task>)");
    EXPECT_EQ(late.tickExactlyOnce(), Status::FAILURE);
    EXPECT_EQ(node->task("torpedoes").state, TaskMsg::SKIPPED);
}

TEST_F(MissionTest, NestedTasksGiveTheFocusBack) {
    auto t = tree(R"(<Task name="gate" props="gate"><Sequence>
                       <Task name="style"><Wait msec="1000"/></Task><Wait msec="1000"/></Sequence></Task>)");
    EXPECT_EQ(stuck(t, 500ms), Status::RUNNING);
    EXPECT_TRUE(node->focused.empty());
    EXPECT_EQ(stuck(t, 1s), Status::RUNNING);
    EXPECT_EQ(node->focused, std::vector<std::string>{"gate"});
    t.haltTree();
    EXPECT_TRUE(node->focused.empty());
    EXPECT_EQ(node->task("gate").state, TaskMsg::PENDING);
    EXPECT_EQ(node->task("style").state, TaskMsg::SUCCEEDED);
}

// Whole searches

TEST_F(MissionTest, FindStopsAtTheSightOfIt) {
    auto t = tree(R"(<SubTree ID="Find" prop="gate"/>)");
    int ticks = 0;
    EXPECT_EQ(run(t,
                  [&] {
                      turn();
                      arrive();
                      if (sent().mode[YAW] == SetpointMsg::VELOCITY && ++ticks == 30) {
                          see(makeProp("gate", 5.0, 0.0, -0.2));
                      }
                  }),
              Status::SUCCESS);
    EXPECT_EQ(ticks, 30);
    EXPECT_EQ(sent().mode[YAW], SetpointMsg::HOLD);
}

TEST_F(MissionTest, FindLooksWhateverComesOfItsMoves) {
    // Against a wall: it can neither turn nor step ahead, but the gate comes into view.
    auto t = tree(R"(<SubTree ID="Find" prop="gate" steps="2"/>)");
    double waited = 0.0;
    EXPECT_EQ(run(t,
                  [&] {
                      vehicle().onError(report(2.0, 2.0));
                      if ((waited += 0.05) > 30.0) {
                          see(makeProp("gate", 5.0, 0.0, -0.2));
                      }
                  }),
              Status::SUCCESS);
    // And if it never does, that takes a bounded time.
    see(std::vector<Prop>{});
    auto never = tree(R"(<SubTree ID="Find" prop="gate" steps="2"/>)");
    EXPECT_EQ(stuck(never, 90s), Status::FAILURE);
}

TEST_F(MissionTest, FindKeepsItsDistanceFromWhatIsOnTheMap) {
    // Not in sight, it may still be there: a step on, but not up to it.
    see(makeProp("torpedo_board", 5.0, 0.0, -1.2, 0.0, 0));
    auto t = tree(R"(<SubTree ID="Find" prop="torpedo_board" view_x="-2.8"/>)");
    double furthest = 0.0;
    EXPECT_EQ(run(t,
                  [&] {
                      turn();
                      arrive();
                      furthest = std::max(furthest, vehicle().target(X));
                  }),
              Status::FAILURE);
    EXPECT_NEAR(furthest, 3.7, 1e-6);
}

TEST_F(MissionTest, GoToGoesAroundWhatIsInTheWay) {
    auto nowhere = tree(R"(<SubTree ID="GoTo" prop="octagon" x="0.0" y="0.0"/>)");
    EXPECT_EQ(nowhere.tickExactlyOnce(), Status::FAILURE);
    EXPECT_EQ(sent().id, 0u);

    see(makeProp("octagon", 10.0, 0.0, 0.0));
    auto t = tree(R"(<SubTree ID="GoTo" prop="octagon" x="0.0" y="0.0"/>)");
    EXPECT_EQ(run(
                  t,
                  [&] {
                      Pose &pose = vehicle().pose;
                      const double dx = vehicle().target(X) - pose[X];
                      const double dy = vehicle().target(Y) - pose[Y];
                      const double left = std::hypot(dx, dy);
                      const double part = left > 0.025 ? 0.025 / left : 1.0;
                      const double x = pose[X] + part * dx;
                      const double y = pose[Y] + part * dy;
                      if (x < 4.5 || x > 5.0 || std::fabs(y) > 0.5) {  // a post
                          pose[X] = x;
                          pose[Y] = y;
                      }
                      vehicle().onError(report(left));
                  },
                  120s),
              Status::SUCCESS);
    EXPECT_NEAR(vehicle().pose[X], 10.0, 0.3);
}

// Actuators, with drivers of their own to talk to

class ActuatorTest : public MissionTest {
   protected:
    using LaunchTorpedo = MissionNode::LaunchTorpedo;
    using SetDropper = MissionNode::SetDropper;
    using SetGrabber = MissionNode::SetGrabber;

    void SetUp() override {
        MissionTest::SetUp();
        drivers = rclcpp::Node::make_shared("drivers");
        torpedo_service = drivers->create_service<LaunchTorpedo>(
            "launch_torpedo", [this](const std::shared_ptr<rmw_request_id_t> header,
                                     const std::shared_ptr<LaunchTorpedo::Request> request) {
                calls.push_back((request->open ? "open torpedo " : "close torpedo ") +
                                std::to_string(request->torpedo_id));
                if (answers) {
                    LaunchTorpedo::Response response;
                    response.success = works;
                    response.message = works ? "Launched." : "Jammed.";
                    torpedo_service->send_response(*header, response);
                }
            });
        dropper_service = drivers->create_service<SetDropper>(
            "set_dropper", [this](const std::shared_ptr<SetDropper::Request> request,
                                  const std::shared_ptr<SetDropper::Response> response) {
                calls.push_back((request->open ? "open dropper " : "close dropper ") +
                                std::to_string(request->dropper_id));
                response->success = works;
            });
        grabber_service = drivers->create_service<SetGrabber>(
            "set_grabber", [this](const std::shared_ptr<SetGrabber::Request> request,
                                  const std::shared_ptr<SetGrabber::Response> response) {
                calls.push_back(request->open ? "open grabber" : "close grabber");
                response->success = works;
            });
        executor.add_node(drivers);
        executor.add_node(node);
        spinUntil([this] {
            return node->launch_torpedo->service_is_ready() && node->set_dropper->service_is_ready() &&
                   node->set_grabber->service_is_ready();
        });
    }

    void spinUntil(const std::function<bool()> &done, const std::chrono::milliseconds limit = 10s) {
        const auto deadline = std::chrono::steady_clock::now() + limit;
        while (!done() && std::chrono::steady_clock::now() < deadline) {
            executor.spin_some();
            std::this_thread::sleep_for(1ms);
        }
        ASSERT_TRUE(done());
    }

    // The drivers live on wall time, and so does the mission meanwhile.
    Status serve(BT::Tree &tree, const std::chrono::milliseconds limit = 10s) {
        Status status = tree.tickExactlyOnce();
        auto last = std::chrono::steady_clock::now();
        const auto deadline = last + limit;
        while (status == Status::RUNNING && last < deadline) {
            executor.spin_some();
            std::this_thread::sleep_for(1ms);
            const auto now = std::chrono::steady_clock::now();
            clock->advance(now - last);
            last = now;
            status = tree.tickExactlyOnce();
        }
        return status;
    }

    void expectCalls(const std::vector<std::string> &expected) {
        spinUntil([&] { return calls.size() >= expected.size(); });
        EXPECT_EQ(calls, expected);
    }

    std::shared_ptr<rclcpp::Node> drivers;
    rclcpp::executors::SingleThreadedExecutor executor;
    rclcpp::Service<LaunchTorpedo>::SharedPtr torpedo_service;
    rclcpp::Service<SetDropper>::SharedPtr dropper_service;
    rclcpp::Service<SetGrabber>::SharedPtr grabber_service;
    std::vector<std::string> calls;
    bool answers = true;
    bool works = true;
};

TEST_F(ActuatorTest, FiresOnceAndCloses) {
    auto t = tree(R"(<Sequence><FireTorpedo id="0" dwell_msec="100"/><FireTorpedo id="0" dwell_msec="100"/>
                       <FireTorpedo id="1" dwell_msec="100"/></Sequence>)");
    EXPECT_EQ(serve(t), Status::SUCCESS);
    expectCalls({"open torpedo 0", "close torpedo 0", "open torpedo 1", "close torpedo 1"});
    EXPECT_EQ(node->progress.spent, (std::set<std::string>{"torpedo_0", "torpedo_1"}));
}

TEST_F(ActuatorTest, KeepsStillUntilThePayloadHasLeft) {
    auto t = tree(R"(<DropMarker id="0" dwell_msec="60000"/>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    spinUntil([this] { return !calls.empty(); });
    for (int i = 0; i < 100 && node->progress.spent.empty(); ++i) {
        executor.spin_some();
        std::this_thread::sleep_for(5ms);
        EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    }
    EXPECT_TRUE(node->progress.spent.contains("marker_0"));
    clock->advance(59s);
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    EXPECT_EQ(calls.size(), 1u);
    clock->advance(2s);
    EXPECT_EQ(t.tickExactlyOnce(), Status::SUCCESS);
    expectCalls({"open dropper 0", "close dropper 0"});
}

TEST_F(ActuatorTest, TheNextOneIsOnTheBlackboard) {
    auto t = tree(R"(<Sequence><DropMarker id="{@marker}" dwell_msec="50"/><DropMarker id="{@marker}" dwell_msec="50"/>
                       <FireTorpedo id="{@torpedo}" dwell_msec="50"/><DropMarker id="{@marker}" dwell_msec="50"/>
                     </Sequence>)");
    node->tree.emplace(std::move(t));
    EXPECT_EQ(serve(*node->tree), Status::FAILURE);  // there is no third marker
    EXPECT_EQ(node->tree->rootBlackboard()->get<int>("marker"), 2);
    EXPECT_EQ(node->tree->rootBlackboard()->get<int>("torpedo"), 1);
    EXPECT_EQ(calls[2], "open dropper 1");
}

TEST_F(ActuatorTest, TorpedoOneTakesZeroAlong) {
    auto t = tree(R"(<Sequence><FireTorpedo id="1" dwell_msec="50"/><FireTorpedo id="0" dwell_msec="50"/></Sequence>)");
    EXPECT_EQ(serve(t), Status::SUCCESS);
    expectCalls({"open torpedo 1", "close torpedo 1"});
}

TEST_F(ActuatorTest, ARefusalOrSilenceFailsAndMayBeTriedAgain) {
    works = false;
    auto refused = tree(R"(<FireTorpedo id="0"/>)");
    EXPECT_EQ(serve(refused), Status::FAILURE);
    EXPECT_TRUE(node->progress.spent.empty());
    works = true;
    answers = false;
    auto silent = tree(R"(<FireTorpedo id="0"/>)");
    const double started = clock->seconds();
    EXPECT_EQ(serve(silent), Status::FAILURE);
    EXPECT_NEAR(clock->seconds() - started, 3.0, 0.5);
    answers = true;
    auto again = tree(R"(<FireTorpedo id="0" dwell_msec="50"/>)");
    EXPECT_EQ(serve(again), Status::SUCCESS);
}

TEST_F(ActuatorTest, WhatADriverSaysLateStillCounts) {
    // The task it belongs to runs out of time between the request and the answer.
    auto t = tree(R"(<Task name="bins" budget_sec="0.02"><DropMarker id="0"/></Task>)");
    EXPECT_EQ(t.tickExactlyOnce(), Status::RUNNING);
    clock->advance(50ms);
    EXPECT_EQ(t.tickExactlyOnce(), Status::FAILURE);
    EXPECT_TRUE(node->progress.spent.empty());
    spinUntil([this] {
        node->collect();
        return node->progress.spent.contains("marker_0");
    });
    auto again = tree(R"(<DropMarker id="0"/>)");
    EXPECT_EQ(again.tickExactlyOnce(), Status::SUCCESS);
    EXPECT_EQ(calls, std::vector<std::string>{"open dropper 0"});
    // A refusal says that it is still there.
    works = false;
    auto refused = tree(R"(<Task name="again" budget_sec="0.02"><DropMarker id="1"/></Task>)");
    EXPECT_EQ(refused.tickExactlyOnce(), Status::RUNNING);
    clock->advance(50ms);
    EXPECT_EQ(refused.tickExactlyOnce(), Status::FAILURE);
    spinUntil([this] { return calls.size() == 2; });
    for (int i = 0; i < 20; ++i) {
        executor.spin_some();
        node->collect();
        std::this_thread::sleep_for(5ms);
    }
    EXPECT_FALSE(node->progress.spent.contains("marker_1"));
}

TEST_F(ActuatorTest, NoDriverFailsAfterAWhile) {
    dropper_service.reset();
    spinUntil([this] { return !node->set_dropper->service_is_ready(); });
    auto t = tree(R"(<DropMarker id="0"/>)");
    const double started = clock->seconds();
    EXPECT_EQ(serve(t), Status::FAILURE);
    EXPECT_NEAR(clock->seconds() - started, 2.0, 0.5);
}

TEST_F(ActuatorTest, GrabberOpensAndCloses) {
    auto t = tree(
        R"(<Sequence><Grabber closed="true" dwell_msec="50"/><Grabber closed="false" dwell_msec="50"/></Sequence>)");
    EXPECT_EQ(serve(t), Status::SUCCESS);
    expectCalls({"close grabber", "open grabber"});
}

// Whole runs of MissionNode::execute() and its parts

class ExecuteTest : public ::testing::Test {
   protected:
    // A mission file holding just `body`, loaded the way `mission` loads one.
    void load(const std::string &body) {
        const std::filesystem::path path = scratch("execute_test_mission.xml");
        std::ofstream(path) << R"(<root BTCPP_format="4" main_tree_to_execute="Run"><BehaviorTree ID="Run">)" << body
                            << "</BehaviorTree></root>";
        node = std::make_shared<MissionNode>();
        clock = std::make_unique<TestClock>();
        node->parameters.mission = path.string();
        node->parameters.groot_port = 0;
        ASSERT_TRUE(node->load_mission());
        kill(false);
        node->armed = true;
        node->vehicle.pose[Z] = -1.0;
        reset(true);
        heartbeat();
    }

    void kill(const bool killed) {
        std_msgs::msg::Bool msg;
        msg.data = killed;
        node->kill_callback(msg);
    }

    void reset(const bool new_run, const double x = 0.0) {
        MissionNode::PoseReset msg;
        msg.new_run = new_run;
        msg.x = x;
        msg.count = ++resets;
        msg.header.stamp.sec = static_cast<int>(100 + resets);
        node->reset_callback(msg);
    }

    // sub_control, `off` from the target of the last command.
    void heartbeat(const double off = 0.0) {
        Vehicle::ErrorMsg error;
        error.command_id = sent().id;
        error.mode.fill(SetpointMsg::POSITION);
        error.xy_measured = error.z_measured = true;
        error.pos_error[0] = off;
        node->vehicle.onError(error);
    }

    // Steps for `time`, with a heartbeat each. Whether the run is still going on.
    bool go(const std::chrono::milliseconds time, const double off = 0.0) {
        for (auto left = time; left > 0ms; left -= 50ms) {
            heartbeat(off);
            if (!node->step()) {
                return false;
            }
            clock->advance(50ms);
        }
        return true;
    }

    const SetpointMsg &sent() { return node->vehicle.last_sent; }

    void expectStopped() {
        for (const std::size_t axis : {X, Y, Z, YAW}) {
            EXPECT_EQ(sent().mode[axis], SetpointMsg::HOLD);
        }
    }

    std::shared_ptr<MissionNode> node;
    std::unique_ptr<TestClock> clock;
    unsigned resets = 0;
};

TEST_F(ExecuteTest, NothingStartsBeforeThereIsATime) {
    // In simulation it is 0 until the first /clock, and every deadline set then would be over at the second.
    load(R"(<Wait msec="1000"/>)");
    const auto listening = node->create_subscription<SetpointMsg>("motion_setpoint", 10, [](const SetpointMsg &) {});
    node->vehicle.odometry_stamp = rclcpp::Time(200, 0, RCL_ROS_TIME);
    rcl_clock_t *time = node->get_clock()->get_clock_handle();
    ASSERT_EQ(rcl_enable_ros_time_override(time), RCL_RET_OK);
    std::atomic<bool> active{false};
    std::thread waiting([&] { active = node->activate(); });
    std::this_thread::sleep_for(300ms);
    EXPECT_FALSE(active);
    ASSERT_EQ(rcl_set_ros_time_override(time, std::chrono::nanoseconds(200s).count()), RCL_RET_OK);
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!active && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(5ms);
    }
    EXPECT_TRUE(active);
    node->interrupt();
    waiting.join();
}

TEST_F(ExecuteTest, StatusSaysWhatTheMissionWaitsFor) {
    load(R"(<Wait msec="1000"/>)");
    kill(true);
    std::vector<std::string> warnings;
    const auto subscription = node->create_subscription<StatusMsg>(
        "mission/status", rclcpp::QoS(1).transient_local(), [&](const StatusMsg &msg) { warnings = msg.warnings; });
    std::thread waiting([&] { node->activate(); });
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (warnings.empty() && std::chrono::steady_clock::now() < deadline) {
        executor.spin_some();
        std::this_thread::sleep_for(5ms);
    }
    node->interrupt();
    waiting.join();
    // By which the supervisor knows one that hears nothing.
    EXPECT_EQ(warnings, std::vector<std::string>{"waiting for " + std::string(RELEASE)});
}

TEST_F(ExecuteTest, AKillWhileTheDiverLetsGoStartsTheDelayAgain) {
    load(R"(<Wait msec="1000"/>)");
    node->parameters.start_delay = 5.0;
    const auto listening = node->create_subscription<SetpointMsg>("motion_setpoint", 10, [](const SetpointMsg &) {});
    node->vehicle.odometry_stamp = rclcpp::Time(1000, 0, RCL_ROS_TIME);
    std::atomic<bool> active{false};
    std::thread waiting([&] { active = node->activate(); });
    const auto pass = [&](const std::chrono::milliseconds time) {
        for (auto left = time; left > 0ms; left -= 50ms) {
            clock->advance(50ms);
            heartbeat();
            std::this_thread::sleep_for(5ms);
        }
        std::this_thread::sleep_for(60ms);
    };
    pass(4s);
    kill(true);
    pass(3s);
    EXPECT_FALSE(active);
    kill(false);
    reset(true);
    pass(4s);
    EXPECT_FALSE(active);
    pass(2s);
    EXPECT_TRUE(active);
    node->interrupt();
    waiting.join();
    node->begin();
    EXPECT_EQ(node->progress.run, static_cast<std::int64_t>(1'000'000'000) * (100 + resets));
}

TEST_F(ExecuteTest, WhoeverLetsGoOfTheVehicleEndsTheRun) {
    load(R"(<Wait msec="60000"/>)");
    const auto panel = std::make_shared<rclcpp::Node>("panel");
    const auto commands = panel->create_publisher<SetpointMsg>("motion_setpoint", 10);
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    const auto listen = [&](const std::chrono::milliseconds time) {
        const auto deadline = std::chrono::steady_clock::now() + time;
        while (!node->let_go && std::chrono::steady_clock::now() < deadline) {
            executor.spin_some();
            std::this_thread::sleep_for(5ms);
        }
        return node->let_go;
    };
    SetpointMsg command;
    command.mode.fill(SetpointMsg::EFFORT);
    // Before the run it is what the vehicle does anyway.
    node->setpoint_callback(command);
    node->begin();
    ASSERT_TRUE(go(100ms));
    // Its own, and one that holds the vehicle, as a diver's push of a panel's button may.
    node->vehicle.goLimp();
    command.mode[Z] = SetpointMsg::HOLD;
    commands->publish(command);
    EXPECT_FALSE(listen(500ms));
    ASSERT_TRUE(go(100ms));
    command.mode[Z] = SetpointMsg::EFFORT;
    commands->publish(command);
    ASSERT_TRUE(listen(5s));
    EXPECT_FALSE(go(100ms));
    node->finish();
    EXPECT_EQ(node->state, StatusMsg::STOPPED);
    EXPECT_TRUE(node->progress.over) << "or the supervisor carries on with it";
    for (std::size_t axis = 0; axis < 6; ++axis) {
        EXPECT_EQ(sent().mode[axis], SetpointMsg::EFFORT);
        EXPECT_EQ(sent().effort[axis], 0.0);
    }
}

TEST_F(ExecuteTest, SubControlTellsThatSomebodyLetGoOfTheVehicle) {
    // Its sender did not wait until the mission would hear it too.
    const auto says = [&](const bool let_go, const unsigned resets_so_far) {
        MissionNode::ControllerStatus status;
        status.armed = true;
        status.let_go = let_go;
        status.command_id = sent().id;
        status.pose_resets = resets_so_far;
        node->status_callback(status);
        return node->let_go;
    };
    load(R"(<Wait msec="60000"/>)");
    node->begin();
    EXPECT_FALSE(says(true, resets)) << "since the release";
    node->vehicle.moveTo({1.0, 0.0, -1.0, UNSET, UNSET, UNSET});
    EXPECT_FALSE(says(false, resets));
    node->vehicle.goLimp();
    EXPECT_FALSE(says(true, resets)) << "the mission itself";
    node->vehicle.moveTo({1.0, 0.0, -1.0, UNSET, UNSET, UNSET});
    EXPECT_FALSE(says(false, resets));
    EXPECT_FALSE(says(true, resets + 1)) << "a kill and a release, of which it has not heard yet";
    EXPECT_FALSE(says(false, resets));
    ASSERT_TRUE(go(100ms));
    EXPECT_TRUE(says(true, resets));
    EXPECT_FALSE(go(100ms));
    node->finish();
    EXPECT_EQ(node->state, StatusMsg::STOPPED);
    EXPECT_TRUE(node->progress.over);
}

TEST_F(ExecuteTest, WhoeverLetsGoWhileTheMissionIsReplacedEndsTheRunToo) {
    // Not if sub_control had not moved the vehicle yet, nor if the mission had let go of it itself: it does if it is
    // interrupted at the surface.
    struct Case {
        double z;
        bool moved, interrupted, ends;
    };
    const std::string file = scratch("checkpoint.json");
    for (const auto &[z, moved, interrupted, ends] : {Case{-1.0, true, false, true},
                                                      {-1.0, false, false, false},
                                                      {-0.31, true, false, true},
                                                      {-0.31, true, true, false}}) {
        std::filesystem::remove(file);
        resets = 0;
        load(R"(<Sequence><Surface anywhere="true" hold_msec="100"/><Wait msec="60000"/></Sequence>)");
        node->checkpoint = file;
        node->vehicle.pose[Z] = z;
        node->begin();
        if (z < -0.5) {
            node->vehicle.moveTo({1.0, 0.0, -1.0, UNSET, UNSET, UNSET});
        } else {
            ASSERT_TRUE(go(5s));
        }
        MissionNode::ControllerStatus status;
        status.armed = true;
        status.pose_resets = resets;
        status.command_id = moved ? sent().id : 0;
        node->status_callback(status);
        if (interrupted) {
            node->interrupt();
            node->finish();
        }
        node = std::make_shared<MissionNode>();
        clock = std::make_unique<TestClock>();
        node->checkpoint = file;
        ASSERT_TRUE(node->restore()) << z << moved << interrupted;
        status.let_go = true;
        node->status_callback(status);
        EXPECT_EQ(node->let_go, ends) << z << moved << interrupted;
    }
}

TEST_F(ExecuteTest, AMissionThatEndsAtTheSurfaceFloatsThere) {
    for (const std::string ending : {"<AlwaysSuccess/>", "<AlwaysFailure/>"}) {
        load(R"(<Sequence><Surface anywhere="true" hold_msec="100"/>)" + ending + "</Sequence>");
        node->vehicle.pose[Z] = -0.31;
        node->begin();
        EXPECT_FALSE(go(10s));
        node->finish();
        for (const Axis axis : {X, Z, YAW}) {
            EXPECT_EQ(sent().mode[axis], SetpointMsg::EFFORT) << ending;
            EXPECT_EQ(sent().effort[axis], 0.0) << "no propeller turns while the divers come";
        }
    }
}

TEST_F(ExecuteTest, TheBlackboardSaysWhosePicturesHangOnTheLeft) {
    load(R"(<Wait msec="1000"/>)");
    node->begin();
    EXPECT_TRUE(go(100ms));
    EXPECT_EQ(node->tree->rootBlackboard()->get<std::string>("left_role"), "");
    MissionNode::PropArray map;
    map.props = {makeProp("gate", 5.0, 0.0, -0.2)};
    addLabel(map.props[0], "left_role", "SEARCH");
    node->props_callback(node->vision, map);
    EXPECT_TRUE(go(100ms));
    EXPECT_EQ(node->tree->rootBlackboard()->get<std::string>("left_role"), "SEARCH");
}

TEST_F(ExecuteTest, LettingGoIsSaidUntilItIsHeard) {
    const auto limp = [](const SetpointMsg &msg) {
        return std::ranges::all_of(msg.mode, [](const auto mode) { return mode == SetpointMsg::EFFORT; }) &&
               std::ranges::all_of(msg.effort, [](const auto effort) { return effort == 0.0; });
    };
    // sub_control, that has taken up nothing since it came back.
    const auto deaf = [&](const std::chrono::milliseconds time) {
        for (auto left = time; left > 0ms; left -= 50ms) {
            Vehicle::ErrorMsg error;
            error.command_id = 0;
            node->vehicle.onError(error);
            EXPECT_TRUE(node->lettingGo());
            clock->advance(50ms);
        }
    };
    const auto end = [&] {
        load(R"(<Surface anywhere="true" hold_msec="100"/>)");
        node->vehicle.pose[Z] = -0.31;
        node->begin();
        EXPECT_FALSE(go(10s));
        node->finish();
        EXPECT_TRUE(limp(sent()));
    };

    end();
    heartbeat();
    EXPECT_FALSE(node->lettingGo()) << "heard at once, as nearly always";

    end();
    std::uint64_t last = sent().id;
    deaf(2s);
    EXPECT_GE(sent().id, last + 3);
    // It announces itself, which sends the targets again: that must not stand for having heard it.
    node->resets = resets + 1;
    last = sent().id;
    deaf(2s);
    EXPECT_EQ(sent().id, last) << "the reset that is to come may have begun another run";
    reset(false);
    EXPECT_GT(sent().id, last);
    EXPECT_TRUE(limp(sent()));
    heartbeat();
    EXPECT_FALSE(node->lettingGo());

    // Another run's vehicle is not to be let go.
    for (const bool killed_first : {true, false}) {
        end();
        last = sent().id;
        if (killed_first) {
            kill(true);
            kill(false);
        } else {
            reset(true);
        }
        clock->advance(1s);
        EXPECT_FALSE(node->lettingGo());
        EXPECT_EQ(sent().id, last);
    }
}

TEST_F(ExecuteTest, AKillEndsTheRun) {
    load(R"(<Task name="gate"><Move x="3.0" y="0.0"/></Task>)");
    node->begin();
    EXPECT_TRUE(go(1s, 1.0));
    const std::uint64_t before = sent().id;
    kill(true);
    kill(false);  // before a tick: what is released is the next run's
    EXPECT_FALSE(go(1s, 1.0));
    node->finish();
    EXPECT_EQ(node->state, StatusMsg::STOPPED);
    EXPECT_TRUE(node->progress.over);
    EXPECT_EQ(sent().id, before) << "not even a stop";
}

TEST_F(ExecuteTest, ANewRunEndsThisOne) {
    load(R"(<Move x="3.0" y="0.0"/>)");
    node->begin();
    EXPECT_TRUE(go(1s, 1.0));
    const std::uint64_t before = sent().id;
    // Armed again: whether that is still this run, only the reset can tell.
    node->resets = resets + 1;
    EXPECT_TRUE(go(5s, 1.0));
    EXPECT_EQ(sent().id, before);
    reset(true);
    EXPECT_FALSE(go(1s, 1.0));
    node->finish();
    EXPECT_EQ(node->state, StatusMsg::STOPPED);
    EXPECT_EQ(sent().id, before);
}

TEST_F(ExecuteTest, SubControlThatComesBackCarriesOn) {
    load(R"(<Sequence><Move x="3.0" y="0.0" timeout_msec="10000"/><Wait msec="1000"/></Sequence>)");
    node->begin();
    EXPECT_TRUE(go(5s, 1.2));
    const std::uint64_t before = sent().id;
    node->armed = false;
    EXPECT_TRUE(go(4s, 1.2));
    node->armed = true;
    node->resets = resets + 1;
    EXPECT_TRUE(go(1s, 1.2));
    EXPECT_EQ(sent().id, before);
    reset(false);  // its targets are gone, and nothing has moved
    EXPECT_GT(sent().id, before);
    EXPECT_DOUBLE_EQ(sent().position[X], 3.0);
    EXPECT_EQ(sent().mode[X], SetpointMsg::POSITION);
    node->vehicle.pose[X] = 2.0;
    EXPECT_TRUE(go(4s, 1.0));                 // the deadline waited too
    EXPECT_NEAR(node->elapsed(), 14.0, 0.2);  // the run's clock did not
    EXPECT_FALSE(go(5s));
    EXPECT_EQ(node->state, StatusMsg::SUCCEEDED);
}

TEST_F(ExecuteTest, NoTickWithoutSubControl) {
    load(R"(<Move x="3.0" y="0.0" timeout_msec="3000"/>)");
    node->begin();
    EXPECT_TRUE(go(1s, 1.0));
    const std::uint64_t before = sent().id;
    for (int i = 0; i < 200; ++i) {  // silent for 10 s
        clock->advance(50ms);
        EXPECT_TRUE(node->step());
    }
    EXPECT_TRUE(go(1s, 1.0));
    EXPECT_GT(sent().id, before);
    node->failsafe = true;  // it goes on reporting, with the thrusters off
    EXPECT_TRUE(go(10s, 1.0));
    node->failsafe = false;
    EXPECT_FALSE(go(5s));
    EXPECT_EQ(node->state, StatusMsg::SUCCEEDED);
}

TEST_F(ExecuteTest, EndlessRetryLetsTheCallbacksIn) {
    load(R"(<RetryUntilSuccessful num_attempts="-1"><Move frame="path_1" x="0.0" y="0.0"/></RetryUntilSuccessful>)");
    std::thread execution([this] { node->execute(); });
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    const auto wait = [&](const std::function<bool()> &done) {
        while (!done() && std::chrono::steady_clock::now() < deadline) {
            heartbeat();
            clock->advance(5ms);
            std::this_thread::sleep_for(5ms);
        }
    };
    int spins = 0;
    wait([&] { return ++spins > 40; });
    MissionNode::PropArray props;
    props.props = {makeProp("path_1", 1.0, 0.0, -1.7)};
    node->props_callback(node->vision, props);
    wait([&] { return node->state != StatusMsg::RUNNING; });
    EXPECT_EQ(node->state, StatusMsg::SUCCEEDED);
    node->interrupt();
    execution.join();
}

TEST_F(ExecuteTest, FailedRunHoldsStill) {
    load(R"(<Sequence><Velocity x="0.25" duration_msec="100"/><AlwaysFailure/></Sequence>)");
    node->begin();
    EXPECT_FALSE(go(5s));
    EXPECT_EQ(node->state, StatusMsg::FAILED);
    node->finish();
    expectStopped();
    EXPECT_TRUE(node->progress.over);
}

TEST_F(ExecuteTest, InterruptedRunHoldsStill) {
    // SIGINT or SIGTERM mid-run: the velocity the tree started must not carry on.
    load(R"(<Task name="drive"><Velocity x="0.25"/></Task>)");
    std::atomic<bool> beating{true};
    std::thread heart([&] {
        while (beating) {
            clock->advance(5ms);
            std::this_thread::sleep_for(5ms);
        }
    });
    const auto started = std::chrono::steady_clock::now();
    std::thread execution([this] { node->execute(); });
    std::this_thread::sleep_for(300ms);
    node->interrupt();
    execution.join();
    beating = false;
    heart.join();
    EXPECT_LT(std::chrono::steady_clock::now() - started, 3s);
    expectStopped();
    EXPECT_FALSE(node->progress.over);  // for the next process to carry on with
    EXPECT_EQ(node->task("drive").state, TaskMsg::PENDING);
}

TEST_F(ExecuteTest, WhatFailsAtEveryTickIsLoggedOnce) {
    static std::vector<std::string> said;
    said.clear();
    const auto usual = rcutils_logging_get_output_handler();
    rcutils_logging_set_output_handler([](const rcutils_log_location_t *, int, const char *, rcutils_time_point_value_t,
                                          const char *format, va_list *args) {
        std::array<char, 256> line{};
        std::vsnprintf(line.data(), line.size(), format, *args);
        said.emplace_back(line.data());
    });
    load(R"(<Repeat num_cycles="2">
              <Sequence>
                <ReactiveFallback>
                  <Sequence name="enough"><PropSeen prop="octagon"/></Sequence>
                  <Wait msec="5000"/>
                </ReactiveFallback>
                <Wait msec="1000"/>
              </Sequence>
            </Repeat>)");
    node->begin();
    EXPECT_FALSE(go(15s));
    rcutils_logging_set_output_handler(usual);
    EXPECT_EQ(std::ranges::count_if(said, [](const std::string &line) { return line.ends_with("enough failed"); }), 2)
        << "once in each cycle";
}

TEST_F(ExecuteTest, TimeLeftIsOnTheBlackboard) {
    load(R"(<Fallback><ReactiveFallback><ScriptCondition code="@time_left &lt; 890 &amp;&amp; @elapsed &gt; 9"/>
              <Wait msec="60000"/></ReactiveFallback></Fallback>)");
    node->begin();
    EXPECT_TRUE(go(9s));
    EXPECT_FALSE(go(2s));
    EXPECT_NEAR(node->time_left(), 890.0, 0.2);
}

TEST_F(ExecuteTest, AProcessThatDiedIsReplaced) {
    const std::string body = R"(
        <Sequence>
          <Task name="gate"><Script code="@side := -1; @role := 'SEARCH'; @home_x := 4.5"/></Task>
          <Task name="slalom"><Wait msec="5000"/></Task>
          <ForceSuccess><Task name="bins"><Task name="search"><Wait msec="60000"/></Task></Task></ForceSuccess>
          <Task name="home"><Script code="done := @role .. @side .. @home_x"/></Task>
        </Sequence>)";
    const std::string file = scratch("checkpoint.json");
    std::filesystem::remove(file);
    load(body);
    node->checkpoint = file;
    node->begin();
    node->use("marker_0");
    EXPECT_TRUE(go(10s));
    // Dead, without a word. Its place is taken a while later, twice.
    for (const int crashes : {1, 2}) {
        const auto stamp = resets;
        node.reset();
        load(body);
        node->checkpoint = file;
        node->progress = {};
        ASSERT_TRUE(node->restore());
        EXPECT_EQ(node->progress.run, static_cast<std::int64_t>(1'000'000'000) * (100 + 1)) << stamp;
        node->begin();
        EXPECT_EQ(node->task("gate").state, TaskMsg::SUCCEEDED);
        EXPECT_EQ(node->task("bins").state, TaskMsg::PENDING);
        EXPECT_EQ(node->task("search").crashes, crashes);
        EXPECT_EQ(node->task("bins").crashes, 0);
        EXPECT_EQ(node->tree->rootBlackboard()->get<int>("marker"), 1);
        EXPECT_TRUE(go(1s) == (crashes == 1)) << "the task that brings it down is given up the second time";
    }
    EXPECT_EQ(node->state, StatusMsg::SUCCEEDED);
    EXPECT_EQ(node->task("search").state, TaskMsg::FAILED);
    EXPECT_TRUE(node->tree->rootBlackboard()->get<std::string>("done").starts_with("SEARCH-1"));
    node->finish();
    EXPECT_TRUE(Checkpoint::load(file)->over);
}

TEST_F(ExecuteTest, WhatItRanIntoIsGoneAroundByTheNextProcessToo) {
    const std::string body = R"(<RetryUntilSuccessful num_attempts="9"><Move x="6.0" y="0.0" around="true"/>
                                </RetryUntilSuccessful>)";
    const std::string file = scratch("checkpoint.json");
    std::filesystem::remove(file);
    load(body);
    node->checkpoint = file;
    node->vehicle.pose[X] = 2.0;
    node->begin();
    EXPECT_TRUE(go(9s, 2.0));
    ASSERT_EQ(node->bumps.size(), 1u);
    node->report();
    node.reset();
    load(body);
    node->checkpoint = file;
    node->progress = {};
    ASSERT_TRUE(node->restore());
    node->vehicle.pose[X] = 1.5;
    node->begin();
    EXPECT_TRUE(go(100ms, 2.0));
    EXPECT_GT(std::fabs(node->vehicle.targets[Y]), 0.8);
}

TEST_F(ExecuteTest, TheWayItHasComeIsKnownToTheNextProcessToo) {
    const std::string body = R"(<Wait msec="10000000"/>)";
    const std::string file = scratch("checkpoint.json");
    std::filesystem::remove(file);
    load(body);
    node->checkpoint = file;
    node->begin();
    double far = 0.0;
    const auto swim = [&](const double length) {
        for (const double to = far + length; far < to; far += 0.05) {
            node->vehicle.pose[X] = far;
            ASSERT_TRUE(go(50ms));
        }
    };
    // From the start on and without gaps, but no longer than it needs to be: a line of the file for each point of it.
    const auto expectTheWay = [&] {
        const auto &way = node->way;
        ASSERT_GT(way.size(), 150u);
        EXPECT_LE(way.size(), 400u);
        EXPECT_EQ(way.front().x, 0.0);
        EXPECT_NEAR(way.back().x, far, 0.7);
        for (std::size_t i = 1; i < way.size(); ++i) {
            ASSERT_GT(way[i].x, way[i - 1].x);
            ASSERT_LT(way[i].x - way[i - 1].x, 0.7);
        }
    };
    swim(100.0);
    expectTheWay();
    node->report();
    node.reset();
    load(body);
    node->checkpoint = file;
    node->progress = {};
    ASSERT_TRUE(node->restore());
    node->begin();
    swim(50.0);
    expectTheWay();
}

TEST_F(ExecuteTest, TheCheckpointIsNoOlderThanASecond) {
    load(R"(<Sequence><Script code="@objects += 1"/><Wait msec="60000"/></Sequence>)");
    node->checkpoint = scratch("checkpoint.json");
    const auto objects = [this] {
        return std::get<double>(Checkpoint::load(node->checkpoint)->blackboard.at("objects"));
    };
    node->begin();
    EXPECT_TRUE(go(1s));
    EXPECT_EQ(objects(), 0.0);
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (objects() < 1.0 && std::chrono::steady_clock::now() < deadline) {
        rclcpp::spin_some(node);
        std::this_thread::sleep_for(20ms);
    }
    EXPECT_EQ(objects(), 1.0);
}

TEST_F(ExecuteTest, ACheckpointOfAnotherRunIsNotCarriedOnWith) {
    const std::string file = scratch("checkpoint.json");
    Checkpoint old;
    old.run = 42;
    old.tasks.push_back({"gate", TaskMsg::SUCCEEDED, 60.0, 0});
    old.way = {{0.0, 0.0}, {6.0, 0.3}};
    old.bumps = {{5.0, 1.0}};
    old.save(file);
    node = std::make_shared<MissionNode>();
    clock = std::make_unique<TestClock>();
    node->checkpoint = file;
    ASSERT_TRUE(node->restore());
    reset(true);
    EXPECT_FALSE(node->resume);
    EXPECT_TRUE(node->progress.tasks.empty());
    // Or it would have been through the gate already.
    EXPECT_TRUE(node->way.empty());
    EXPECT_TRUE(node->bumps.empty());
}

TEST_F(ExecuteTest, ACheckpointFollowsThePose) {
    load(R"(<Wait msec="60000"/>)");
    node->checkpoint = scratch("checkpoint.json");
    node->begin();
    reset(false, 2.0);
    const auto saved = Checkpoint::load(node->checkpoint);
    ASSERT_TRUE(saved);
    EXPECT_DOUBLE_EQ(saved->odom[0], 2.0);
    EXPECT_EQ(saved->resets, resets);
}

TEST(Checkpoints, SurviveTheDisk) {
    const std::string file = scratch("roundtrip.json");
    Checkpoint saved;
    saved.run = 1'797'969'600'123'456'789;
    saved.started = saved.run + 5;
    saved.resets = 3;
    saved.followed = true;
    saved.odom = {1.5, -2.0, 0.25};
    saved.arguments = {"-p", "role:=SEARCH"};
    saved.tasks = {{"gate", TaskMsg::SUCCEEDED, 61.5, 0}, {"slalom", TaskMsg::RUNNING, 3.0, 1}};
    saved.spent = {"torpedo_0"};
    saved.bumps = {{2.5, 0.0}, {-1.0, 3.25}};
    saved.way = {{0.0, 0.0}, {0.1, 0.02}, {0.2, 0.04}};
    saved.blackboard = {{"role", "SEARCH"}, {"side", -1.0}, {"start_heading", UNSET}};
    saved.save(file);
    const auto loaded = Checkpoint::load(file);
    ASSERT_TRUE(loaded);
    EXPECT_EQ(loaded->run, saved.run);
    EXPECT_EQ(loaded->started, saved.started);
    EXPECT_TRUE(loaded->followed);
    EXPECT_EQ(loaded->odom, saved.odom);
    EXPECT_EQ(loaded->arguments, saved.arguments);
    ASSERT_EQ(loaded->tasks.size(), 2u);
    EXPECT_EQ(loaded->tasks[1].name, "slalom");
    EXPECT_EQ(loaded->tasks[1].crashes, 1);
    EXPECT_EQ(loaded->spent, saved.spent);
    ASSERT_EQ(loaded->bumps.size(), 2u);
    EXPECT_EQ(loaded->bumps[1].x, -1.0);
    EXPECT_EQ(loaded->bumps[1].y, 3.25);
    ASSERT_EQ(loaded->way.size(), 3u);
    EXPECT_EQ(loaded->way[2].x, 0.2);
    EXPECT_EQ(loaded->way[2].y, 0.04);
    EXPECT_EQ(std::get<std::string>(loaded->blackboard.at("role")), "SEARCH");
    EXPECT_EQ(std::get<double>(loaded->blackboard.at("side")), -1.0);
    EXPECT_FALSE(loaded->blackboard.contains("start_heading"));  // nan is as good as unset
    std::ofstream(file) << "{\"run\": 1,";
    EXPECT_FALSE(Checkpoint::load(file));
    EXPECT_FALSE(Checkpoint::load(file + ".none"));
}

TEST_F(ExecuteTest, StatusSaysWhatTheMissionIsDoing) {
    load(R"(<Sequence><Task name="gate" props="gate"><Wait msec="1000"/></Task>
              <Task name="slalom"><Wait msec="60000"/></Task></Sequence>)");
    node->parameters.start_heading = 0.5;
    StatusMsg::SharedPtr status;
    const auto subscription = node->create_subscription<StatusMsg>(
        "mission/status", rclcpp::QoS(1).transient_local(), [&](const StatusMsg::SharedPtr msg) { status = msg; });
    node->begin();
    EXPECT_TRUE(go(3s));
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    const auto deadline = std::chrono::steady_clock::now() + 5s;  // it is published once a second
    const auto control = node->create_publisher<sub_control_interfaces::msg::ControllerStatus>("control/status", 1);
    sub_control_interfaces::msg::ControllerStatus away;
    away.pose_resets = resets;
    while (node->armed && std::chrono::steady_clock::now() < deadline) {
        control->publish(away);
        executor.spin_some();
        std::this_thread::sleep_for(5ms);
    }
    EXPECT_EQ(node->resets, resets);
    EXPECT_TRUE(go(100ms));
    const auto says_why = [&] {
        return status && std::ranges::any_of(status->warnings, [](const std::string &warning) {
                   return warning.find("sub_control to arm") != std::string::npos;
               });
    };
    while (!says_why() && std::chrono::steady_clock::now() < deadline) {
        executor.spin_some();
        std::this_thread::sleep_for(5ms);
    }
    EXPECT_TRUE(says_why());
    ASSERT_TRUE(status);
    EXPECT_EQ(status->state, StatusMsg::RUNNING);
    EXPECT_EQ(status->task, "slalom");
    EXPECT_EQ(status->role, "SURVEY");
    EXPECT_FLOAT_EQ(status->start_heading, 0.5);
    ASSERT_EQ(status->tasks.size(), 2u);
    EXPECT_EQ(status->tasks[0].state, TaskMsg::SUCCEEDED);
    EXPECT_NEAR(status->time_left, 900.0 - status->elapsed, 0.01);
}

}  // namespace
