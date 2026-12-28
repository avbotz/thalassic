#pragma once

// The world and sim_sub_low share simulated time and take turns in one thread, so a servo's second takes no time.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <geometry_msgs/msg/quaternion.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>

#include <Eigen/Geometry>

#include "sub_sim_drivers/sim_sub_low.hpp"

class Stonefish : public ::testing::Test {
   protected:
    using Parameters = std::vector<rclcpp::Parameter>;

    struct Answer {
        bool success = false;
        std::string message;
        double after = 0.0;  // [s]
    };

    static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
    static void TearDownTestSuite() { rclcpp::shutdown(); }

    void SetUp() override {
        executor.add_node(world);
        clock = world->create_publisher<rosgraph_msgs::msg::Clock>("/clock", 10);
    }

    void start(Parameters parameters = {}) {
        if (sub_low) {
            executor.remove_node(sub_low);
            sub_low.reset();
            publishers.clear();
            kept.clear();
        }
        parameters.emplace_back("use_sim_time", true);
        sub_low = std::make_shared<sub_sim_drivers::SimSubLow>(
            rclcpp::NodeOptions().parameter_overrides(parameters).use_clock_thread(false));
        executor.add_node(sub_low);
        run(0.01);
    }

    static void refuse(const Parameters& parameters) {
        const auto options =
            rclcpp::NodeOptions().parameter_overrides(parameters).arguments({"--ros-args", "-r", "__node:=refused"});
        EXPECT_THROW(sub_sim_drivers::SimSubLow{options}, std::exception);
    }

    // DDS takes a moment to join a new topic to the others, which simulated time does not wait for.
    void await(const std::function<bool()>& met, const std::string& what) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!met()) {
            ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "nobody is there for " << what;
            executor.spin_some();
        }
    }

    void settle() { executor.spin_all(std::chrono::seconds(1)); }

    void run(double seconds) {
        const auto steps = std::llround(seconds / 0.01);
        for (int i = 0; i < steps; ++i) {
            time += std::chrono::milliseconds(10);
            rosgraph_msgs::msg::Clock msg;
            msg.clock = now();
            await([&] { return clock->get_subscription_count() > 0; }, "/clock");
            clock->publish(msg);
            await([&] { return sub_low->now() == now(); }, "the time");
            settle();
        }
    }

    rclcpp::Time now() const { return rclcpp::Time(time.count(), RCL_ROS_TIME); }

    template <class Msg>
    std::shared_ptr<std::vector<Msg>> hear(const std::string& topic, const rclcpp::QoS& qos = rclcpp::QoS(100)) {
        const auto heard = std::make_shared<std::vector<Msg>>();
        const auto subscription =
            world->create_subscription<Msg>(topic, qos, [heard](const Msg& msg) { heard->push_back(msg); });
        kept.push_back(subscription);
        await([&] { return subscription->get_publisher_count() > 0; }, topic);
        settle();
        return heard;
    }

    template <class Msg>
    void say(const std::string& topic, const Msg& msg) {
        auto& publisher = publishers[topic];
        if (!publisher) {
            publisher = world->create_publisher<Msg>(topic, rclcpp::QoS(100));
            await([&] { return publisher->get_subscription_count() > 0; }, topic);
        }
        std::static_pointer_cast<rclcpp::Publisher<Msg>>(publisher)->publish(msg);
        settle();
    }

    template <class Service>
    Answer ask(const std::string& name, const typename Service::Request& request) {
        const auto client = world->create_client<Service>(name);
        await([&] { return client->service_is_ready(); }, name);
        const auto future = client->async_send_request(std::make_shared<typename Service::Request>(request)).share();
        const auto answered = [&] { return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready; };
        const rclcpp::Time asked = now();
        settle();
        while (!answered() && (now() - asked).seconds() < 5.0) {
            run(0.01);
        }
        if (!answered()) {
            ADD_FAILURE() << name << " does not answer";
            return {};
        }
        return {future.get()->success, future.get()->message, (now() - asked).seconds()};
    }

    rclcpp::Node::SharedPtr world = std::make_shared<rclcpp::Node>("stonefish");
    std::shared_ptr<sub_sim_drivers::SimSubLow> sub_low;

   private:
    rclcpp::executors::SingleThreadedExecutor executor;
    std::chrono::nanoseconds time{0};
    rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock;
    std::vector<rclcpp::SubscriptionBase::SharedPtr> kept;
    std::map<std::string, rclcpp::PublisherBase::SharedPtr> publishers;
};

inline geometry_msgs::msg::Quaternion message(const Eigen::Quaterniond& q) {
    return geometry_msgs::msg::Quaternion().set__x(q.x()).set__y(q.y()).set__z(q.z()).set__w(q.w());
}
