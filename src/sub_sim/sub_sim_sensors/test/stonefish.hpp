#ifndef SUB_SIM_SENSORS_TEST_STONEFISH_HPP_
#define SUB_SIM_SENSORS_TEST_STONEFISH_HPP_

// A pretend Stonefish around one of the components, and whoever uses that on the vehicle. They share simulated time and
// take turns, so a servo's second takes no time. Tests act and look only through topics, services and parameters.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <geometry_msgs/msg/quaternion.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <std_srvs/srv/set_bool.hpp>

#include <Eigen/Geometry>

class Stonefish : public ::testing::Test {
   protected:
    using SetBool = std_srvs::srv::SetBool;
    using Parameters = std::vector<rclcpp::Parameter>;

    // What holds a body in its place until it is asked to let go.
    struct Glue {
        rclcpp::Service<SetBool>::SharedPtr service;
        bool holds = true;
        bool stuck = false;
        int asked = 0;
        double asked_at = 0.0;  // [s] the last time
    };

    struct Answer {
        bool success = false;
        std::string message;
        double after = 0.0;  // [s] the request
    };

    static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
    static void TearDownTestSuite() { rclcpp::shutdown(); }

    void SetUp() override {
        executor.add_node(world);
        clock = world->create_publisher<rosgraph_msgs::msg::Clock>("/clock", 10);
    }

    template <class Component>
    void start(Parameters parameters = {}) {
        if (component) {  // whatever knew the last one starts anew
            executor.remove_node(component);
            component.reset();
            publishers.clear();
            kept.clear();
        }
        parameters.emplace_back("use_sim_time", true);
        // Its clock takes its turn with the rest
        component =
            std::make_shared<Component>(rclcpp::NodeOptions().parameter_overrides(parameters).use_clock_thread(false));
        executor.add_node(component);
        run(0.01);
    }

    template <class Component>
    static void refuse(const Parameters& parameters) {
        const auto options = rclcpp::NodeOptions().parameter_overrides(parameters);
        EXPECT_THROW(Component(rclcpp::NodeOptions(options).arguments({"--ros-args", "-r", "__node:=refused"})),
                     std::invalid_argument);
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

    // Simulated time, 10 ms at a time.
    void run(double seconds) {
        const auto steps = std::llround(seconds / 0.01);
        for (int i = 0; i < steps; ++i) {
            time += std::chrono::milliseconds(10);
            rosgraph_msgs::msg::Clock msg;
            msg.clock = now();
            await([&] { return clock->get_subscription_count() > 0; }, "/clock");
            clock->publish(msg);
            await([&] { return component->now() == now(); }, "the time");
            settle();
        }
    }

    rclcpp::Time now() const { return rclcpp::Time(time.count(), RCL_ROS_TIME); }

    // Everything that is said on a topic from now on.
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

    Glue& glue(const std::string& name) {
        Glue& glue = glues[name];
        glue.service = world->create_service<SetBool>(
            name, [&](const std::shared_ptr<SetBool::Request> request, std::shared_ptr<SetBool::Response> response) {
                ++glue.asked;
                glue.asked_at = now().seconds();
                response->success = !glue.stuck;
                response->message = glue.stuck ? "no such joint" : "";
                glue.holds = glue.stuck ? glue.holds : request->data;
            });
        return glue;
    }

    // Until it is answered.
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
    std::shared_ptr<rclcpp::Node> component;
    std::map<std::string, Glue> glues;

   private:
    rclcpp::executors::SingleThreadedExecutor executor;
    std::chrono::nanoseconds time{0};  // as Stonefish's clock begins
    rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock;
    std::vector<rclcpp::SubscriptionBase::SharedPtr> kept;
    std::map<std::string, rclcpp::PublisherBase::SharedPtr> publishers;
};

inline geometry_msgs::msg::Vector3 message(const Eigen::Vector3d& v) {
    return geometry_msgs::msg::Vector3().set__x(v.x()).set__y(v.y()).set__z(v.z());
}

inline geometry_msgs::msg::Quaternion message(const Eigen::Quaterniond& q) {
    return geometry_msgs::msg::Quaternion().set__x(q.x()).set__y(q.y()).set__z(q.z()).set__w(q.w());
}

inline Eigen::Vector3d vector(const geometry_msgs::msg::Vector3& v) { return {v.x, v.y, v.z}; }

inline Eigen::Quaterniond quaternion(const geometry_msgs::msg::Quaternion& q) { return {q.w, q.x, q.y, q.z}; }

#endif  // SUB_SIM_SENSORS_TEST_STONEFISH_HPP_
