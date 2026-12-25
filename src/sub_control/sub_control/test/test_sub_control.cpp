// sub_control itself, around a vehicle and an EKF that are only pretended: what starts its thrusters, and what must
// not.

#include "sub_control/sub_control.hpp"

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>

#include "vehicle_fixture.hpp"

using namespace std::chrono_literals;
using diagnostic_msgs::msg::DiagnosticArray;
using sub_control_interfaces::msg::ControllerStatus;
using sub_control_interfaces::msg::MotionSetpoint;
using sub_control_interfaces::msg::PoseReset;
using sub_control_interfaces::msg::ThrusterCommand;

// It stays 1 m deep, released and armed, with nothing asked of it yet.
class SubControlTest : public ::testing::Test {
   protected:
    static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
    static void TearDownTestSuite() { rclcpp::shutdown(); }

    void SetUp() override {
        kill_switch = world->create_publisher<std_msgs::msg::Bool>("kill_switch", rclcpp::QoS(1).transient_local());
        start_ekf();
        depth = world->create_publisher<nav_msgs::msg::Odometry>("odometry/depth", rclcpp::SensorDataQoS());
        imu = world->create_publisher<sensor_msgs::msg::Imu>("imu/data", rclcpp::SensorDataQoS());
        dvl = world->create_publisher<geometry_msgs::msg::TwistWithCovarianceStamped>("dvl/velocity",
                                                                                      rclcpp::SensorDataQoS());
        set_pose = world->create_service<robot_localization::srv::SetPose>(
            "set_pose", [](const std::shared_ptr<robot_localization::srv::SetPose::Request>,
                           std::shared_ptr<robot_localization::srv::SetPose::Response>) {});
        reset_pose = world->create_client<std_srvs::srv::Trigger>("sub_control/reset_pose");
        setpoints = world->create_publisher<MotionSetpoint>("motion_setpoint", 10);
        subscriptions = {
            world->create_subscription<ThrusterCommand>("control/thrusters", 50,
                                                        [this](const ThrusterCommand& msg) { on_thrusters(msg); }),
            world->create_subscription<ControllerStatus>("control/status", 50,
                                                         [this](const ControllerStatus& msg) { status = msg; }),
            world->create_subscription<PoseReset>("control/pose_reset", rclcpp::QoS(10).transient_local(),
                                                  [this](const PoseReset& msg) { resets.push_back(msg); }),
            world->create_subscription<DiagnosticArray>("/diagnostics", 10,
                                                        [this](const DiagnosticArray& msg) { on_diagnostics(msg); }),
            world->create_subscription<geometry_msgs::msg::TwistWithCovarianceStamped>(
                "control/reckoned_velocity", rclcpp::SensorDataQoS(),
                [this](const geometry_msgs::msg::TwistWithCovarianceStamped& msg) {
                    if (msg.header.frame_id == "dvl_link") {
                        passed_on.push_back(msg);
                    } else {
                        reckoned = msg.twist.twist.linear.x;
                    }
                }),
            world->create_subscription<geometry_msgs::msg::TwistStamped>(
                "control/expected_velocity", 10,
                [this](const geometry_msgs::msg::TwistStamped& msg) { expected = msg.twist.linear.x; }),
        };
        executor.add_node(world);
        kill(true);
        start();
        ASSERT_TRUE(until([this] { return status && status->killed && status->dvl_ok && status->depth_ok; }));
        kill(false);
        ASSERT_TRUE(until([this] { return !resets.empty(); }));
        ASSERT_TRUE(resets.back().new_run);
    }

    void TearDown() override { stop(); }

    // With a profile that has a gain for each axis, or one of 2025, which had them in one list.
    void start(bool todays_profile = true) {
        std::vector<double> positions;
        std::vector<double> directions;
        std::vector<bool> reversed;
        std::vector<std::string> names;
        std::vector<rclcpp::Parameter> parameters = {
            // To hold a depth takes thrust at any time.
            {"model.restoring.net_buoyancy", 20.0},
            // It says killed before it has heard of a kill, so there is nothing to wait for.
            {"safety.require_kill_cycle", false},
            {"safety.dvl.xy_feedback_off_after", 0.3},
            {"safety.dvl.dead_reckon_for", 0.0},
            // This computer may have more to do than this.
            {"safety.odometry.thrusters_off_after", 10.0},
            {"safety.imu.thrusters_off_after", 10.0},
        };
        for (const ThrusterGeometry& thruster : marlin_thrusters()) {
            positions.insert(positions.end(), thruster.position.begin(), thruster.position.end());
            directions.insert(directions.end(), thruster.direction.begin(), thruster.direction.end());
            reversed.push_back(thruster.reversed);
            names.push_back(std::format("t{}", names.size()));
            parameters.emplace_back("thrusters." + names.back() + ".health", 1.0);
        }
        for (const char* axis : {"x", "y", "z", "roll", "pitch", "yaw"}) {
            const std::string gains = std::string("gains.") + axis;
            for (const char* gain : {".kp", ".ki", ".kd"}) {
                if (todays_profile) {
                    parameters.emplace_back(gains + gain, 0.0);
                }
            }
            if (!todays_profile) {
                parameters.emplace_back(gains, std::vector<double>{7.14, 0.612, 10.2});
            }
        }
        parameters.emplace_back("allocation.thruster_positions", positions);
        parameters.emplace_back("allocation.thruster_directions", directions);
        parameters.emplace_back("allocation.thruster_reversed", reversed);
        parameters.emplace_back("thruster_names", names);
        control = std::make_shared<SubControl>(
            rclcpp::NodeOptions().parameter_overrides(parameters).arguments({"--ros-args", "-r", "__ns:=" + space}));
        executor.add_node(control);
    }

    void stop() {
        if (control) {
            executor.remove_node(control);
            control.reset();
        }
    }

    // All that a crash leaves is the run marker, which an orderly end removes.
    void crash() {
        std::filesystem::path marker;
        ASSERT_TRUE(until([&] {
            for (const auto& file : std::filesystem::directory_iterator("/dev/shm")) {
                if (file.path().filename().string().starts_with("sub_control." + space.substr(1) + ".")) {
                    marker = file.path();
                }
            }
            return !marker.empty();
        }));
        const std::filesystem::path kept = marker.string() + ".kept";
        std::filesystem::create_hard_link(marker, kept);
        stop();
        std::filesystem::rename(kept, marker);
        start();
    }

    void on_thrusters(const ThrusterCommand& msg) {
        ++commands;
        thrust = std::ranges::any_of(msg.command, [](double c) { return c != 0.0; });
        thrusted = thrusted || thrust;
    }

    void on_diagnostics(const DiagnosticArray& msg) {
        for (const auto& task : msg.status) {
            if (task.name.ends_with(": arming")) {
                arming = task.message;
            } else if (task.name.ends_with(": sensors")) {
                sensors = task.message;
            }
        }
    }

    // Another publisher is another EKF, which counts from zero.
    void start_ekf() { odometry = world->create_publisher<nav_msgs::msg::Odometry>("odometry/filtered", 10); }

    void sense() {
        nav_msgs::msg::Odometry pose;
        pose.header.stamp = world->now();
        pose.header.frame_id = "odom";
        pose.child_frame_id = "base_link";
        pose.pose.pose.position.z = -1.0;
        pose.pose.pose.orientation.w = std::cos(heading / 2.0);
        pose.pose.pose.orientation.z = std::sin(heading / 2.0);
        pose.pose.covariance[14] = pose.twist.covariance[0] = pose.twist.covariance[7] = 0.01;
        pose.twist.twist.linear.x = believed;
        odometry->publish(pose);
        depth->publish(pose);
        sensor_msgs::msg::Imu attitude;
        attitude.header.stamp = pose.header.stamp;
        attitude.header.frame_id = "base_link";
        attitude.orientation = pose.pose.pose.orientation;
        imu->publish(attitude);
        if (bottom) {
            geometry_msgs::msg::TwistWithCovarianceStamped velocity;
            velocity.header.stamp = pose.header.stamp;
            velocity.header.frame_id = "dvl_link";
            velocity.twist.twist.linear.x = speed;
            velocity.twist.twist.linear.y = 0.01;
            dvl->publish(velocity);
            readings.push_back(velocity);
        }
    }

    // Lets time pass until `done`, or for as long as `limit`; whether it came true.
    bool until(const std::function<bool()>& done, std::chrono::milliseconds limit = 10s) {
        const auto deadline = std::chrono::steady_clock::now() + limit;
        while (!done()) {
            const auto now = std::chrono::steady_clock::now();
            if (now > deadline) {
                return false;
            }
            if (sensing && now - sensed >= 20ms) {
                sensed = now;
                sense();
            }
            executor.spin_all(10ms);
            std::this_thread::sleep_for(1ms);
        }
        return true;
    }

    // Whether no thruster is commanded for so long.
    bool still(std::chrono::milliseconds duration = 700ms) {
        thrusted = false;
        const int before = commands;
        until([] { return false; }, duration);
        return !thrusted && commands > before;
    }

    void kill(bool killed) {
        std_msgs::msg::Bool msg;
        msg.data = killed;
        kill_switch->publish(msg);
    }

    void send(const std::array<std::uint8_t, NUM_DOF>& mode, double timeout = 0.0) {
        MotionSetpoint msg;
        msg.header.stamp = world->now();
        msg.mode = mode;
        msg.position[Z] = -1.0;
        msg.timeout = timeout;
        msg.id = ++id;
        setpoints->publish(msg);
    }
    bool taken_up() {
        return until([this] { return status->command_id == id && !status->command_rejected; });
    }

    // Asks it to go there, straight ahead. The pose that it is given stays where it is, so its reference runs into the
    // leash.
    bool ahead(double x) {
        MotionSetpoint msg;
        msg.header.stamp = world->now();
        msg.mode = {POSITION, POSITION, KEEP, KEEP, KEEP, KEEP};
        msg.position[X] = x;
        msg.id = ++id;
        setpoints->publish(msg);
        return taken_up();
    }

    // Has it on its way ahead, at 0.5 m/s by the DVL and the EKF, with dead reckoning if the DVL falls silent.
    bool at_full_speed() {
        speed = believed = 0.5;
        return control->set_parameter({"safety.dvl.dead_reckon_for", 60.0}).successful && ahead(10.0) &&
               until([this] { return status->reference_velocity[X] > 0.3; });
    }

    // Asks it to hold the depth it has; whether that starts the thrusters.
    bool dive() {
        send({KEEP, KEEP, POSITION, KEEP, KEEP, KEEP});
        return taken_up() && until([this] { return thrust; });
    }

    // Whether that stops them.
    bool let_go(double timeout = 0.0) {
        send({EFFORT, EFFORT, EFFORT, EFFORT, EFFORT, EFFORT}, timeout);
        return taken_up() && until([this] { return !thrust; });
    }

    static constexpr auto KEEP = MotionSetpoint::KEEP;
    static constexpr auto POSITION = MotionSetpoint::POSITION;
    static constexpr auto HOLD = MotionSetpoint::HOLD;
    static constexpr auto EFFORT = MotionSetpoint::EFFORT;

    // Its own, as the run marker's name has it.
    std::string space = std::format("/test_{}", getpid());
    rclcpp::executors::SingleThreadedExecutor executor;
    rclcpp::Node::SharedPtr world = std::make_shared<rclcpp::Node>("world", space);
    std::shared_ptr<SubControl> control;

    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr kill_switch;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odometry;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr depth;
    rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu;
    rclcpp::Publisher<geometry_msgs::msg::TwistWithCovarianceStamped>::SharedPtr dvl;
    rclcpp::Publisher<MotionSetpoint>::SharedPtr setpoints;
    rclcpp::Service<robot_localization::srv::SetPose>::SharedPtr set_pose;
    rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr reset_pose;
    std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions;

    bool sensing = true;
    bool bottom = true;     // under the DVL
    double speed = 0.0;     // [m/s] over it
    double believed = 0.0;  // by the EKF
    double heading = 0.0;   // [rad]
    std::chrono::steady_clock::time_point sensed;
    std::uint64_t id = 0;

    int commands = 0;
    bool thrust = false;    // in the last command
    bool thrusted = false;  // in any since still() began
    std::optional<ControllerStatus> status;
    std::vector<PoseReset> resets;
    std::string arming;
    std::string sensors;
    double expected = 0.0;           // [m/s] ahead: control/expected_velocity
    std::optional<double> reckoned;  // control/reckoned_velocity
    // The DVL's readings since somebody cleared them, and those that sub_control passed on.
    std::vector<geometry_msgs::msg::TwistWithCovarianceStamped> readings, passed_on;
};

class FaultTest : public SubControlTest, public ::testing::WithParamInterface<std::string> {
   protected:
    // Once it returns, sub_control has the vehicle in a new frame, or has it anew.
    void strike() {
        const std::size_t before = resets.size();
        if (GetParam() == "EkfCrash") {
            start_ekf();
        } else if (GetParam() == "Crash") {
            ASSERT_NO_FATAL_FAILURE(crash());
        } else {
            ASSERT_TRUE(until([this] { return reset_pose->service_is_ready(); }));
            reset_pose->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
        }
        ASSERT_TRUE(until([&] { return resets.size() > before; }));
        EXPECT_FALSE(resets.back().new_run);
    }
};

INSTANTIATE_TEST_SUITE_P(Any, FaultTest, ::testing::Values("EkfCrash", "PoseReset", "Crash"),
                         [](const auto& info) { return info.param; });

TEST_P(FaultTest, DoesNotEndARun) {
    ASSERT_TRUE(dive());
    ASSERT_NO_FATAL_FAILURE(strike());
    EXPECT_FALSE(still());
    EXPECT_TRUE(thrust);
    EXPECT_FALSE(status->let_go);
}

TEST_P(FaultTest, StartsNothingBeforeTheFirstCommand) {
    ASSERT_NO_FATAL_FAILURE(strike());
    EXPECT_TRUE(still());
}

TEST_P(FaultTest, StartsNothingOnceLetGo) {
    ASSERT_TRUE(dive());
    ASSERT_TRUE(let_go());
    ASSERT_NO_FATAL_FAILURE(strike());
    EXPECT_TRUE(still());
    EXPECT_TRUE(status->let_go);
    EXPECT_TRUE(dive());
}

TEST_F(SubControlTest, DoesNotRunWithoutGains) {
    stop();
    EXPECT_THROW(start(false), std::invalid_argument);
}

TEST_F(SubControlTest, LetGoUntilSomethingAsksForMotion) {
    EXPECT_TRUE(until([this] { return status->let_go; }));
    ASSERT_TRUE(dive());
    EXPECT_FALSE(status->let_go);
    EXPECT_EQ(status->mode[Z], POSITION);
    // An EFFORT that times out turns into a HOLD, but not this one.
    ASSERT_TRUE(let_go(0.1));
    EXPECT_TRUE(still());
    EXPECT_TRUE(status->let_go);
    // Not a depth that it holds
    EXPECT_EQ(status->mode[Z], EFFORT);
    EXPECT_TRUE(until([this] { return arming.starts_with("armed, but let go"); }));
    send({HOLD, HOLD, HOLD, KEEP, KEEP, HOLD});
    EXPECT_TRUE(taken_up());
    bottom = false;
    EXPECT_TRUE(still());
    EXPECT_FALSE(status->dvl_ok);
    EXPECT_TRUE(dive());
    EXPECT_FALSE(status->let_go);
}

TEST_F(SubControlTest, LettingGoOfOneAxisAfterTheOtherCounts) {
    ASSERT_TRUE(dive());
    send({EFFORT, EFFORT, EFFORT, KEEP, KEEP, KEEP});
    ASSERT_TRUE(taken_up());
    EXPECT_FALSE(status->let_go);
    send({KEEP, KEEP, KEEP, EFFORT, EFFORT, EFFORT});
    ASSERT_TRUE(taken_up());
    EXPECT_TRUE(status->let_go);
    ASSERT_NO_FATAL_FAILURE(crash());
    EXPECT_TRUE(still());
}

TEST_F(SubControlTest, ACrashOnTheWayUpLeavesItNeutral) {
    ASSERT_TRUE(dive());
    // As a mission keeps it up, before it lets go
    MotionSetpoint up;
    up.header.stamp = world->now();
    up.mode[Z] = EFFORT;
    up.effort[Z] = 20.0;
    up.surfacing = true;
    up.id = ++id;
    setpoints->publish(up);
    ASSERT_TRUE(taken_up());
    ASSERT_FALSE(still());
    const std::size_t before = resets.size();
    ASSERT_NO_FATAL_FAILURE(crash());
    ASSERT_TRUE(until([&] { return resets.size() > before; }));
    EXPECT_TRUE(still());
    EXPECT_TRUE(dive());
}

TEST_F(SubControlTest, LetsGoWhileThePoseIsBeingReZeroed) {
    ASSERT_TRUE(dive());
    ASSERT_TRUE(until([this] { return reset_pose->service_is_ready(); }));
    // Without odometry it does not end, and the thrusters keep their last command meanwhile.
    sensing = false;
    const auto answer = reset_pose->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
    ASSERT_TRUE(until([&] { return answer.wait_for(0s) == std::future_status::ready; }));
    EXPECT_TRUE(thrust);
    ASSERT_TRUE(let_go());
    sensing = true;
    ASSERT_TRUE(until([this] { return resets.size() > 1; }));
    EXPECT_TRUE(still());
}

TEST_F(SubControlTest, LetsGoBeforeItHasTakenUpTheRunOfOneThatCrashed) {
    ASSERT_TRUE(dive());
    sensing = false;
    ASSERT_NO_FATAL_FAILURE(crash());
    ASSERT_TRUE(until([this] { return setpoints->get_subscription_count() > 0; }));
    ASSERT_TRUE(let_go());
    EXPECT_FALSE(status->armed);
    sensing = true;
    ASSERT_TRUE(until([this] { return status->armed; }));
    EXPECT_TRUE(still());
}

TEST_F(SubControlTest, DeadReckoningStaysWhereSomethingHoldsTheVehicle) {
    ASSERT_TRUE(control->set_parameter({"safety.dvl.dead_reckon_for", 60.0}).successful);
    for (const bool held : {false, true}) {
        speed = 0.3;
        bottom = true;
        ASSERT_TRUE(ahead(10.0));
        ASSERT_TRUE(until([this] { return expected > 0.2; }));
        if (held) {
            speed = 0.0;
            ASSERT_TRUE(until([this] { return expected == 0.0; }));
        }
        bottom = false;
        reckoned.reset();
        ASSERT_TRUE(until([this] { return reckoned.has_value(); }));
        EXPECT_EQ(*reckoned == 0.0, held) << *reckoned;
    }
    // Back is another way, and it goes there at once, though its reference had run on by half a metre.
    until([] { return false; }, 500ms);
    ASSERT_TRUE(ahead(-10.0));
    EXPECT_TRUE(until([this] { return *reckoned < -0.1; }, 2s));
}

TEST_F(SubControlTest, DeadReckoningStaysWhereSomethingTurnedTheVehicle) {
    for (const bool stopped : {false, true}) {
        bottom = true;
        heading = 0.0;
        ASSERT_TRUE(at_full_speed());
        ASSERT_TRUE(until([this] { return expected > 0.3; }));
        bottom = false;
        until([] { return false; }, 200ms);
        heading = stopped ? 0.2 : 0.08;
        until([] { return false; }, 1500ms);
        ASSERT_TRUE(reckoned);
        if (stopped) {
            EXPECT_NEAR(*reckoned, 0.0, 1e-3);
            EXPECT_NEAR(expected, 0.0, 1e-3);
        } else {
            EXPECT_GT(*reckoned, 0.3);
            EXPECT_GT(expected, 0.3);
        }
    }
}

TEST_F(SubControlTest, DeadReckoningStaysThereAlsoIfTheDvlWasSilentFromTheStart) {
    bottom = false;
    until([] { return false; }, 1s);
    ASSERT_TRUE(at_full_speed());
    ASSERT_TRUE(reckoned);
    EXPECT_GT(*reckoned, 0.2);
    heading = 0.2;
    EXPECT_TRUE(until([this] { return std::abs(*reckoned) < 1e-3; }, 2s)) << *reckoned;
}

TEST_F(SubControlTest, AStopThatTheEkfDoesNotBelieveGoesPastItsGate) {
    ASSERT_TRUE(at_full_speed());
    EXPECT_TRUE(passed_on.empty());
    speed = 0.0;
    readings.clear();
    ASSERT_TRUE(until([this] { return passed_on.size() > 2; }, 500ms));
    // They are the DVL's own, as they came: with its stamps, and in its frame.
    ASSERT_GE(readings.size(), 3u);
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(passed_on[i], readings[i]) << i;
    }
    EXPECT_TRUE(until([this] { return expected == 0.0; }, 200ms));
}

TEST_F(SubControlTest, WhereItWasStoppedItStandsUntilTheDvlIsBack) {
    ASSERT_TRUE(at_full_speed());
    EXPECT_GT(status->wrench_command[X], 5.0);
    // The DVL falls silent before a third reading that says so.
    speed = 0.0;
    readings.clear();
    ASSERT_TRUE(until([this] { return readings.size() == 2; }));
    bottom = false;
    ASSERT_TRUE(until([this] { return !passed_on.empty(); }, 2s));
    EXPECT_EQ(passed_on.front(), readings.front());
    believed = 0.0;
    // The estimate stands still. Pushed on, a vehicle that got free meanwhile would swim away from it.
    reckoned.reset();
    ASSERT_TRUE(until([this] { return reckoned.has_value(); }));
    until([] { return false; }, 500ms);
    EXPECT_EQ(*reckoned, 0.0);
    EXPECT_GT(status->reference_velocity[X], 0.2);
    EXPECT_NEAR(status->wrench_command[X], 0.0, 1.0);
    // Back is another way.
    ASSERT_TRUE(ahead(-10.0));
    EXPECT_TRUE(until([this] { return *reckoned < -0.1 && status->wrench_command[X] < -5.0; }));
}

TEST_F(SubControlTest, WhatIsHeldIsNotPushedOnWhileNobodyCanTellThatItGotFree) {
    // The feedback goes by the DVL's last reading for longer than the test takes.
    for (const auto& [name, value] : {std::pair{"gains.x.kp", 1.08},
                                      {"gains.x.ki", 0.216},
                                      {"safety.dvl.dead_reckon_for", 60.0},
                                      {"safety.dvl.xy_feedback_off_after", 5.0}}) {
        ASSERT_TRUE(control->set_parameter({name, value}).successful) << name;
    }
    // It does not get to where it should be, and is pushed there harder and harder.
    ASSERT_TRUE(ahead(0.4));
    ASSERT_TRUE(until(
        [this] { return status->reference_position[X] > 0.39 && std::abs(status->reference_velocity[X]) < 1e-3; }));
    until([] { return false; }, 1500ms);
    const double pushed = status->wrench_command[X];
    ASSERT_GT(pushed, 10.0);
    bottom = false;
    until([] { return false; }, 800ms);
    double most = 0.0;
    until(
        [&] {
            most = std::max(most, std::abs(status->wrench_command[X]));
            return false;
        },
        1s);
    EXPECT_LT(most, 0.2 * pushed);
    bottom = true;
    EXPECT_TRUE(until([&] { return status->wrench_command[X] > 0.5 * pushed; }));
}

TEST_F(SubControlTest, SentBackItLeavesBehindWhatPressedItOnWhileItWasHeld) {
    for (const auto& [name, value] : {std::pair{"gains.x.kp", 1.08},
                                      {"gains.x.ki", 0.216},
                                      {"safety.dvl.dead_reckon_for", 60.0},
                                      {"safety.dvl.xy_feedback_off_after", 0.6}}) {
        ASSERT_TRUE(control->set_parameter({name, value}).successful) << name;
    }
    for (const bool heard : {true, false}) {
        bottom = true;
        believed = 0.0;
        ASSERT_TRUE(ahead(0.4));
        ASSERT_TRUE(until(
            [this] { return status->reference_position[X] > 0.39 && std::abs(status->reference_velocity[X]) < 1e-3; }));
        until([] { return false; }, 2500ms);
        ASSERT_GT(status->integral[X], 0.2) << heard;
        bottom = heard;
        until([] { return false; }, 800ms);
        ASSERT_TRUE(ahead(-0.3));
        // The EKF goes by the reference, which is still ahead of the vehicle when it turns back.
        believed = -0.2;
        EXPECT_TRUE(until([this] { return status->integral[X] < 0.05; }, 2500ms))
            << heard << ' ' << status->integral[X];
    }
}

TEST_F(SubControlTest, DeadReckoningStaysAlsoOnceTheReferenceHasComeToRest) {
    ASSERT_TRUE(control->set_parameter({"safety.dvl.dead_reckon_for", 60.0}).successful);
    ASSERT_TRUE(ahead(0.4));
    ASSERT_TRUE(until(
        [this] { return status->reference_position[X] > 0.39 && std::abs(status->reference_velocity[X]) < 1e-3; }));
    // It waits there, ahead of the vehicle, which does not come.
    until([] { return false; }, 1500ms);
    bottom = false;
    ASSERT_TRUE(until([this] { return reckoned.has_value(); }));
    ASSERT_TRUE(ahead(10.0));
    ASSERT_TRUE(until([this] { return status->reference_velocity[X] > 0.2; }));
    EXPECT_EQ(*reckoned, 0.0);
}

TEST_F(SubControlTest, NothingHoldsAVehicleWithoutThrust) {
    ASSERT_TRUE(ahead(10.0));
    ASSERT_TRUE(until([this] { return sensors.ends_with("it does not go where it is sent"); }));
    kill(true);
    EXPECT_TRUE(until([this] { return sensors == "all fresh"; })) << sensors;
}
