// The simulated torpedoes, droppers, grabber and sensors against a pretend Stonefish: what lets go when, that they
// answer as sub_low does on the vehicle, and that the gyro and the DVL are off by what they are told.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/fluid_pressure.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/range.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <stonefish_ros2/msg/dvl.hpp>
#include <sub_driver_interfaces/srv/launch_torpedo.hpp>
#include <sub_driver_interfaces/srv/set_dropper.hpp>
#include <sub_driver_interfaces/srv/set_grabber.hpp>

#include "sub_sim_sensors/sim_dropper.hpp"
#include "sub_sim_sensors/sim_dvl_remapper.hpp"
#include "sub_sim_sensors/sim_grabber.hpp"
#include "sub_sim_sensors/sim_imu_remapper.hpp"
#include "sub_sim_sensors/sim_pressure_to_depth.hpp"
#include "sub_sim_sensors/sim_torpedo_launcher.hpp"

using namespace std::chrono_literals;
using sub_driver_interfaces::srv::LaunchTorpedo;
using sub_driver_interfaces::srv::SetDropper;
using sub_driver_interfaces::srv::SetGrabber;

class SimSensors : public ::testing::Test {
   protected:
    static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
    static void TearDownTestSuite() { rclcpp::shutdown(); }

    void SetUp() override {
        stonefish = std::make_shared<rclcpp::Node>("stonefish");
        executor.add_node(stonefish);
    }

    template <class Node>
    void start(std::vector<rclcpp::Parameter> parameters = {}) {
        node = std::make_shared<Node>(rclcpp::NodeOptions().parameter_overrides(parameters));
        executor.add_node(node);
    }

    // A glue service, noting what it was asked for.
    void glue(const std::string& name) {
        glue_services.push_back(stonefish->create_service<std_srvs::srv::SetBool>(
            name, [this, name](const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
                               std::shared_ptr<std_srvs::srv::SetBool::Response> response) {
                glued[name].push_back(request->data);
                response->success = true;
            }));
    }

    bool spin_until(const std::function<bool()>& done, std::chrono::milliseconds timeout = 5s) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (!done() && std::chrono::steady_clock::now() < deadline) {
            executor.spin_once(10ms);
        }
        return done();
    }
    void spin_for(std::chrono::milliseconds duration) {
        spin_until([]() { return false; }, duration);
    }

    // The answer, and how long it took.
    template <class Service>
    std::pair<typename Service::Response, std::chrono::duration<double>> call(
        const std::string& name, const typename Service::Request& request) {
        auto client = stonefish->create_client<Service>(name);
        EXPECT_TRUE(spin_until([&]() { return client->service_is_ready(); }));
        const auto start = std::chrono::steady_clock::now();
        auto future = client->async_send_request(std::make_shared<typename Service::Request>(request));
        EXPECT_TRUE(spin_until([&]() { return future.wait_for(0s) == std::future_status::ready; }));
        return {*future.get(), std::chrono::steady_clock::now() - start};
    }

    std::pair<LaunchTorpedo::Response, std::chrono::duration<double>> fire(int id) {
        LaunchTorpedo::Request request;
        request.torpedo_id = id;
        request.open = true;
        return call<LaunchTorpedo>("launch_torpedo", request);
    }

    rclcpp::executors::SingleThreadedExecutor executor;
    rclcpp::Node::SharedPtr stonefish, node;
    std::vector<rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr> glue_services;
    std::map<std::string, std::vector<bool>> glued;
};

TEST_F(SimSensors, TorpedoesLeaveInTheServosOrder) {
    glue("sim/torpedo_0/glue");
    glue("sim/torpedo_1/glue");
    std::vector<double> pushes;
    auto force = stonefish->create_subscription<std_msgs::msg::Float64>(
        "sim/torpedo_0/force", 10, [&](const std_msgs::msg::Float64& msg) { pushes.push_back(msg.data); });
    start<SimTorpedoLauncher>();
    spin_for(300ms);

    const auto [refused, at_once] = fire(1);
    EXPECT_FALSE(refused.success);
    EXPECT_NE(refused.message.find("torpedo 0 is still loaded"), std::string::npos);
    EXPECT_TRUE(glued.empty());

    const auto [fired, moving] = fire(0);
    EXPECT_TRUE(fired.success) << fired.message;
    EXPECT_GE(moving.count(), 0.95);  // sub_low answers once the servo has moved
    EXPECT_EQ(glued["sim/torpedo_0/glue"], std::vector<bool>{false});
    EXPECT_EQ(pushes, std::vector<double>{2.5});  // the actuator's watchdog ends it

    EXPECT_TRUE(fire(1).first.success);
    EXPECT_EQ(glued["sim/torpedo_1/glue"], std::vector<bool>{false});
    EXPECT_TRUE(fire(0).first.success);  // an empty tube opens too
    EXPECT_EQ(glued["sim/torpedo_0/glue"].size(), 1u);
    EXPECT_FALSE(fire(2).first.success);
}

TEST_F(SimSensors, ABallFallsOnceTheGateHasTurned) {
    glue("sim/dropper_ball_0/glue");
    glue("sim/dropper_ball_1/glue");
    std::optional<double> gate;
    auto setpoints = stonefish->create_subscription<sensor_msgs::msg::JointState>(
        "sim/joint_setpoints", 10, [&](const sensor_msgs::msg::JointState& msg) { gate = msg.position.at(0); });
    start<SimDropper>();
    spin_for(300ms);

    SetDropper::Request open, close;
    open.dropper_id = close.dropper_id = 1;
    open.open = true;
    EXPECT_TRUE(call<SetDropper>("set_dropper", close).first.success);
    EXPECT_EQ(gate, 0.0);
    EXPECT_TRUE(glued.empty());
    const auto [opened, moving] = call<SetDropper>("set_dropper", open);
    EXPECT_TRUE(opened.success);
    EXPECT_GE(moving.count(), 0.95);
    EXPECT_EQ(gate, 1.5);
    EXPECT_TRUE(call<SetDropper>("set_dropper", open).first.success);  // an empty one opens too
    EXPECT_EQ(glued["sim/dropper_ball_1/glue"], std::vector<bool>{false});
    EXPECT_FALSE(glued.contains("sim/dropper_ball_0/glue"));
}

TEST_F(SimSensors, ABallThatStaysIsNotDropped) {
    bool stuck = true;
    int asked = 0;
    auto glue_0 = stonefish->create_service<std_srvs::srv::SetBool>(
        "sim/dropper_ball_0/glue", [&](const std::shared_ptr<std_srvs::srv::SetBool::Request>,
                                       std::shared_ptr<std_srvs::srv::SetBool::Response> response) {
            ++asked;
            response->success = !stuck;
            response->message = "no such joint";
        });
    start<SimDropper>();
    spin_for(300ms);

    SetDropper::Request open;
    open.open = true;
    const auto refused = call<SetDropper>("set_dropper", open).first;
    EXPECT_FALSE(refused.success);
    EXPECT_NE(refused.message.find("no such joint"), std::string::npos) << refused.message;
    stuck = false;
    EXPECT_TRUE(call<SetDropper>("set_dropper", open).first.success);
    EXPECT_EQ(asked, 2);
    open.dropper_id = 1;
    EXPECT_FALSE(call<SetDropper>("set_dropper", open).first.success);  // nobody offers this one's glue
}

TEST_F(SimSensors, TheJawsHoldWhatIsBetweenThem) {
    glue("sim/grasp/pill/glue");
    auto vehicle = stonefish->create_publisher<nav_msgs::msg::Odometry>("sim/odometry", 10);
    auto pill = stonefish->create_publisher<nav_msgs::msg::Odometry>("/sim/objects/pill/odometry", 10);
    start<SimGrabber>(
        {{"grasp_point", std::vector<double>{0.0, 0.3, 0.2}}, {"objects", std::vector<std::string>{"pill"}}});
    const auto pill_at = [&](double z) {
        nav_msgs::msg::Odometry msg;
        msg.pose.pose.orientation.w = 1.0;
        vehicle->publish(msg);
        msg.pose.pose.position.y = 0.3;
        msg.pose.pose.position.z = z;
        pill->publish(msg);
        spin_for(100ms);
    };
    ASSERT_TRUE(spin_until([&]() { return pill->get_subscription_count() > 0; }));
    SetGrabber::Request open, close;
    open.open = true;

    pill_at(0.3);
    const auto [missed, moving] = call<SetGrabber>("set_grabber", close);
    EXPECT_TRUE(missed.success);
    EXPECT_GE(moving.count(), 0.95);
    EXPECT_NE(missed.message.find("closed on nothing: pill is 0.10 m"), std::string::npos) << missed.message;
    pill_at(0.22);
    EXPECT_EQ(call<SetGrabber>("set_grabber", close).first.message, "grabber closed on pill");
    EXPECT_EQ(call<SetGrabber>("set_grabber", open).first.message, "grabber opened, let go of pill");
    EXPECT_EQ(glued["sim/grasp/pill/glue"], (std::vector<bool>{true, false}));
}

TEST_F(SimSensors, TheDvlIsPassedOnWithItsStampWhileItSeesTheBottom) {
    std::vector<std::pair<double, double>> heard;  // stamp and velocity
    std::vector<double> ranges;
    auto velocity = stonefish->create_subscription<geometry_msgs::msg::TwistWithCovarianceStamped>(
        "dvl/velocity", 10, [&](const geometry_msgs::msg::TwistWithCovarianceStamped& msg) {
            heard.emplace_back(rclcpp::Time(msg.header.stamp).seconds(), msg.twist.twist.linear.x);
        });
    auto altitude = stonefish->create_subscription<sensor_msgs::msg::Range>(
        "altitude", 10, [&](const sensor_msgs::msg::Range& msg) { ranges.push_back(msg.range); });
    auto dvl = stonefish->create_publisher<stonefish_ros2::msg::DVL>("sim/dvl", 10);
    start<SimDVLRemapper>();
    ASSERT_TRUE(spin_until([&]() {
        return dvl->get_subscription_count() == 1 && velocity->get_publisher_count() == 1 &&
               altitude->get_publisher_count() == 1;
    }));
    for (int i = 0; i < 5; ++i) {
        stonefish_ros2::msg::DVL msg;
        msg.header.stamp = rclcpp::Time(static_cast<int64_t>(i * 1e8));
        msg.velocity.x = i;
        msg.altitude = i == 1 ? -1.0 : 2.0;  // no bottom lock
        dvl->publish(msg);
        spin_for(50ms);
    }
    ASSERT_TRUE(spin_until([&]() { return heard.size() == 4 && ranges.size() == 4; }));
    EXPECT_NEAR(heard[0].first, 0.0, 1e-9);
    EXPECT_NEAR(heard[1].first, 0.2, 1e-9);
    EXPECT_EQ(heard[1].second, 2.0);
}

TEST_F(SimSensors, ADvlIsOffByWhatItIsTold) {
    std::vector<geometry_msgs::msg::Vector3> heard;
    auto velocity = stonefish->create_subscription<geometry_msgs::msg::TwistWithCovarianceStamped>(
        "dvl/velocity", 10,
        [&](const geometry_msgs::msg::TwistWithCovarianceStamped& msg) { heard.push_back(msg.twist.twist.linear); });
    start<SimDVLRemapper>({{"scale", 0.01}, {"turn", 0.1}});
    auto msg = std::make_shared<stonefish_ros2::msg::DVL>();
    msg->velocity.x = 1.0;
    msg->velocity.z = 0.5;
    ASSERT_TRUE(spin_until([&]() { return velocity->get_publisher_count() == 1; }));
    std::dynamic_pointer_cast<SimDVLRemapper>(node)->dvl_callback(msg);
    ASSERT_TRUE(spin_until([&]() { return !heard.empty(); }));
    EXPECT_NEAR(heard[0].x, 1.01 * std::cos(0.1), 1e-9);
    EXPECT_NEAR(heard[0].y, -1.01 * std::sin(0.1), 1e-9);  // to the left of a sensor turned to the right
    EXPECT_NEAR(heard[0].z, 0.505, 1e-9);
    EXPECT_THROW(SimDVLRemapper(rclcpp::NodeOptions().parameter_overrides({{"gaps", 20.0}, {"gap", 3.0}})),
                 std::invalid_argument);
}

TEST_F(SimSensors, TheDvlLosesTheBottomNowAndThen) {
    // The times at which a reading is missing, of ten minutes at 5 Hz.
    const auto missing = [&](const int seed) {
        std::vector<double> times;
        double last = -0.2;
        auto altitude = stonefish->create_subscription<sensor_msgs::msg::Range>(
            "altitude", 10, [&](const sensor_msgs::msg::Range& msg) {
                const double t = rclcpp::Time(msg.header.stamp).seconds();
                for (double gone = last + 0.2; gone < t - 0.1; gone += 0.2) {
                    times.push_back(gone);
                }
                last = t;
            });
        const auto dvl = std::make_shared<SimDVLRemapper>(
            rclcpp::NodeOptions().parameter_overrides({{"gaps", 2.0}, {"gap", 3.0}, {"seed", seed}}));
        EXPECT_TRUE(spin_until([&]() { return altitude->get_publisher_count() == 1; }));
        auto msg = std::make_shared<stonefish_ros2::msg::DVL>();
        for (int i = 0; i <= 3000; ++i) {
            msg->header.stamp = rclcpp::Time(static_cast<int64_t>(i) * 200'000'000);
            dvl->dvl_callback(msg);
            if (i % 5 == 0) {
                executor.spin_all(1s);  // before the queue is full
            }
        }
        spin_for(50ms);
        return times;
    };
    int gaps = 0;
    size_t readings = 0;
    for (int seed = 1; seed <= 5; ++seed) {
        const std::vector<double> times = missing(seed);
        for (size_t i = 0; i < times.size(); ++i) {
            gaps += i == 0 || times[i] - times[i - 1] > 0.3;
        }
        readings += times.size();
    }
    EXPECT_NEAR(gaps, 2 * 50, 25);  // twice a minute
    EXPECT_NEAR(readings * 0.2 / gaps, 3.0, 0.2);
    EXPECT_EQ(missing(1), missing(1));
    EXPECT_NE(missing(1), missing(2));
}

TEST_F(SimSensors, WhatTheGyroGetsWrongAddsUpInTheHeading) {
    std::optional<sensor_msgs::msg::Imu> last;
    auto imu = stonefish->create_subscription<sensor_msgs::msg::Imu>(
        "imu/data", 10, [&](const sensor_msgs::msg::Imu& msg) { last = msg; });
    // Ten turns to the left in 100 s, and what is then between the heading and the true one.
    const auto off_after_ten_turns = [&](const double scale, const double drift) {
        const auto remapper = std::make_shared<SimIMURemapper>(
            rclcpp::NodeOptions().parameter_overrides({{"gyro_scale", scale}, {"gyro_drift", drift}}));
        EXPECT_TRUE(spin_until([&]() { return imu->get_publisher_count() == 1; }));
        const double rate = 2.0 * M_PI * 10.0 / 100.0;
        double yaw = 0.0;
        for (int i = 0; i <= 1000; ++i) {
            // base_link_ned points right, back and down, and turning to the left is negative about down.
            yaw = 0.4 + rate * i * 0.1;
            auto msg = std::make_shared<sensor_msgs::msg::Imu>();
            msg->header.stamp = rclcpp::Time(static_cast<int64_t>(i) * 100'000'000 + 5'000'000'000);
            msg->orientation.z = std::sin((M_PI - yaw) / 2.0);
            msg->orientation.w = std::cos((M_PI - yaw) / 2.0);
            msg->angular_velocity.z = -rate;
            remapper->imu_callback(msg);
        }
        last.reset();
        spin_for(100ms);
        EXPECT_TRUE(last);
        EXPECT_NEAR(last->angular_velocity.z, (1.0 + scale) * rate + drift, 1e-9);
        EXPECT_NEAR(std::hypot(last->orientation.x, last->orientation.y), 0.0, 1e-9);
        return std::remainder(2.0 * std::atan2(last->orientation.z, last->orientation.w) - yaw, 2.0 * M_PI);
    };
    EXPECT_NEAR(off_after_ten_turns(0.0, 0.0), 0.0, 1e-9);
    EXPECT_NEAR(off_after_ten_turns(0.003, 0.0), 0.003 * 20.0 * M_PI, 1e-6);
    EXPECT_NEAR(off_after_ten_turns(-0.003, 0.002), -0.003 * 20.0 * M_PI + 0.002 * 100.0, 1e-6);
}

TEST_F(SimSensors, DepthIsBaseLinksWhateverTheAttitude) {
    std::optional<double> z;
    auto depth = stonefish->create_subscription<nav_msgs::msg::Odometry>(
        "odometry/depth", rclcpp::SensorDataQoS(),
        [&](const nav_msgs::msg::Odometry& msg) { z = msg.pose.pose.position.z; });
    auto pressure = stonefish->create_publisher<sensor_msgs::msg::FluidPressure>("sim/pressure", 10);
    auto filtered = stonefish->create_publisher<nav_msgs::msg::Odometry>("odometry/filtered", 10);
    start<SimPressureToDepth>({{"sensor_position", std::vector<double>{-0.34, 0.0, 0.19}}});
    spin_for(300ms);
    const auto depth_of = [&](double sensor, double at) {
        sensor_msgs::msg::FluidPressure msg;
        msg.header.stamp = rclcpp::Time(static_cast<int64_t>(at * 1e9));
        msg.fluid_pressure = 1000.0 * 9.81 * sensor;
        z.reset();
        pressure->publish(msg);
        EXPECT_TRUE(spin_until([&]() { return z.has_value(); }));
        return z.value_or(NAN);
    };

    EXPECT_NEAR(depth_of(1.0, 10.0), -1.19, 1e-6);  // no attitude yet: level
    nav_msgs::msg::Odometry pitched;
    pitched.header.stamp = rclcpp::Time(static_cast<int64_t>(10e9));
    pitched.pose.pose.orientation.y = std::sin(0.25);  // nose down by 0.5 rad: the sensor, behind, goes up
    pitched.pose.pose.orientation.w = std::cos(0.25);
    filtered->publish(pitched);
    spin_for(100ms);
    EXPECT_NEAR(depth_of(1.0, 10.2), -1.0 - (0.34 * std::sin(0.5) + 0.19 * std::cos(0.5)), 1e-6);
    EXPECT_NEAR(depth_of(1.0, 11.0), -1.19, 1e-6);  // too old
    pitched.header.stamp = rclcpp::Time(static_cast<int64_t>(12e9));
    pitched.pose.pose.orientation.y = NAN;
    filtered->publish(pitched);
    spin_for(100ms);
    EXPECT_NEAR(depth_of(1.0, 12.0), -1.19, 1e-6);  // no attitude at all

    EXPECT_THROW(
        SimPressureToDepth(rclcpp::NodeOptions().parameter_overrides({{"sensor_position", std::vector<double>{1.0}}})),
        std::invalid_argument);
}
