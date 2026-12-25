#pragma once

#include <gtest/gtest.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "behaviortree_cpp/bt_factory.h"
#include "rclcpp/rclcpp.hpp"
#include "sub_mission/mission_clock.hpp"
#include "sub_mission/mission_node.hpp"

inline const std::filesystem::path RESOURCES = SUB_MISSION_RESOURCES;

// A file of this process's own: two runs of the tests at a time would take up each other's missions.
inline std::string scratch(const std::string &name) {
    static const std::filesystem::path directory =
        std::filesystem::path(::testing::TempDir()) / ("sub_mission_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(directory);
    return (directory / name).string();
}

class RosEnvironment : public ::testing::Environment {
   public:
    void SetUp() override { rclcpp::init(0, nullptr); }
    void TearDown() override {
        rclcpp::shutdown();
        std::filesystem::remove_all(std::filesystem::path(scratch("")).parent_path());
    }
};

// Time as MissionClock sees it, moved by the test: minutes of a mission take milliseconds.
class TestClock {
   public:
    TestClock() {
        const std::lock_guard<std::mutex> lock(clock->get_clock_mutex());
        if (rcl_enable_ros_time_override(clock->get_clock_handle()) != RCL_RET_OK) {
            throw std::runtime_error("no time to set");
        }
        set();
        MissionClock::follow(clock, true);
    }

    void advance(const std::chrono::nanoseconds by) {
        const std::lock_guard<std::mutex> lock(clock->get_clock_mutex());
        time += by;
        set();
    }

    double seconds() const { return std::chrono::duration<double>(time).count(); }

    rclcpp::Clock::SharedPtr shared() const { return clock; }

   private:
    void set() { (void)!rcl_set_ros_time_override(clock->get_clock_handle(), time.count()); }

    rclcpp::Clock::SharedPtr clock = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
    std::chrono::nanoseconds time = std::chrono::seconds(1000);
};

// Every packaged tree and mission, as `mission` registers them.
inline void registerTrees(BT::BehaviorTreeFactory &factory) {
    for (const char *directory : {"trees", "missions"}) {
        for (const auto &entry : std::filesystem::directory_iterator(RESOURCES / directory)) {
            factory.registerBehaviorTreeFromFile(entry.path());
        }
    }
}

// As the game file has them.
inline const std::vector<std::string> OBSTACLES = {
    "gate 1.475 0.09",      "gate 0.0 0.04",          "gate -1.475 0.09",   "slalom_* 1.524 0.02", "slalom_* 0.0 0.02",
    "slalom_* -1.524 0.02", "torpedo_board 0.0 0.46", "bin_* 0.0 0.24 0.0", "table 0.0 0.72 0.11",
};

// The drivers of the servos. `moves` says whether that of torpedo_0, marker_1 or the grabber does; `send` is given each
// answer.
class Drivers {
   public:
    using Moves = std::function<bool(const std::string &what, bool open)>;
    using Send = std::function<void(const std::function<void()> &answer)>;

    Drivers(const Moves &moves, const Send &send) : moves(moves), send(send) {
        serve<MissionNode::LaunchTorpedo>(
            "launch_torpedo", [](const auto &request) { return "torpedo_" + std::to_string(request.torpedo_id); });
        serve<MissionNode::SetDropper>(
            "set_dropper", [](const auto &request) { return "marker_" + std::to_string(request.dropper_id); });
        serve<MissionNode::SetGrabber>("set_grabber", [](const auto &) { return std::string("grabber"); });
    }

    // Whether the mission has found them all.
    static bool known(const MissionNode &mission) {
        return mission.launch_torpedo->service_is_ready() && mission.set_dropper->service_is_ready() &&
               mission.set_grabber->service_is_ready();
    }

    rclcpp::Node::SharedPtr node = rclcpp::Node::make_shared("drivers");
    std::vector<rclcpp::ServiceBase::SharedPtr> services;

   private:
    template <class Service, class Name>
    void serve(const char *topic, const Name &name) {
        services.push_back(node->create_service<Service>(
            topic, [this, name](const std::shared_ptr<rclcpp::Service<Service>> service,
                                const std::shared_ptr<rmw_request_id_t> header,
                                const std::shared_ptr<typename Service::Request> request) {
                typename Service::Response response;
                response.success = moves(name(*request), request->open);
                send([service, header, response]() mutable { service->send_response(*header, response); });
            }));
    }

    Moves moves;
    Send send;
};

inline Prop makeProp(const std::string &name, const double x, const double y, const double z, const double yaw = 0.0,
                     const unsigned times_seen = 10, const unsigned id = 1) {
    Prop prop;
    prop.name = name;
    prop.id = times_seen > 0 ? id : 0;
    prop.pose.pose.position.x = x;
    prop.pose.pose.position.y = y;
    prop.pose.pose.position.z = z;
    prop.pose.pose.orientation.z = std::sin(yaw / 2.0);
    prop.pose.pose.orientation.w = std::cos(yaw / 2.0);
    prop.times_seen = times_seen;
    return prop;
}

inline void addLabel(Prop &prop, const std::string &key, const std::string &value) {
    prop.labels.emplace_back();
    prop.labels.back().key = key;
    prop.labels.back().value = value;
}

// The vehicle's, from sub_description's vehicle.yaml, in base_link.
inline void addTools(MissionNode &node) {
    const auto add = [&](const char *name, const double x, const double y, const double z) {
        node.tools[name] = tf2::Transform(tf2::Quaternion::getIdentity(), tf2::Vector3(x, y, z));
    };
    add("dropper_0_link", -0.3575, 0.193, -0.115);
    add("dropper_1_link", -0.3575, 0.225, -0.115);
    add("grasp_link", -0.350735, -0.073819, -0.241335);
    add("torpedo_0_link", 0.35, -0.009676, -0.05146);
    add("torpedo_1_link", 0.35, 0.010095, -0.05146);
    add("front_camera_link", 0.33, 0.0, 0.16631);
    add("down_camera_link", -0.22841, 0.078914, -0.12);
}
