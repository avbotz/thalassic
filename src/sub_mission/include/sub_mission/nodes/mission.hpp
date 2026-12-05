#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "behaviortree_cpp/bt_factory.h"
#include "behaviortree_cpp/loggers/groot2_publisher.h"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "sub_control_interfaces/msg/error.hpp"
#include "sub_mission/nodes/commands.hpp"
#include "sub_mission/vision_client.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"

using namespace std::chrono_literals;

class MissionNode : public rclcpp::Node {
   public:
    MissionNode();

    bool load_mission();
    void activate();
    void execute();
    // False if the mission could not be loaded.
    bool run();

    // Ends the run between ticks, stopping the vehicle. Called from mission.cpp's signal handler: async-signal-safe.
    void interrupt() { interrupted = true; }

    void registerNodes(BT::BehaviorTreeFactory &factory);

    // HOLD on x, y, z and yaw: the vehicle rests where it is, submerged, with no axis holding a target.
    void stop();
    // HOLD on the given axes ([x, y, z, roll, pitch, yaw]) only.
    void hold(const std::array<bool, 6> &axes);

    void kill_callback(const std_msgs::msg::Bool &msg);
    void control_error_callback(const sub_control_interfaces::msg::Error &msg);
    void odometry_callback(const nav_msgs::msg::Odometry &msg);

    // Name (resources/missions/<name>.xml) or path of the mission tree to run.
    std::string mission;
    // Port of the Groot2 live view, which takes the next one too; 0 turns it off.
    unsigned groot_port = 0;
    // SURVEY or SEARCH: the role parameter until SelectGateRole reads it off the gate passed through.
    std::string role;

    bool subAlive() const { return !killed; }
    // control/armed: released after a kill, with its sensors fresh.
    bool controlArmed() const { return armed; }

    VisionClient &vision() { return *vision_client; }

    tf2_ros::Buffer &tfBuffer() { return *tf_buffer; }
    // <namespace>/<name>, as sub_bringup publishes it; the namespace is the robot name.
    std::string frame(const std::string &name) const;

    // Sets the non-NaN axes as targets; they stop moving at a velocity.
    void commandPosition(const std::array<double, 3> &target, bool altitude);
    void commandAttitude(const std::array<double, 3> &target);
    // Axes now moving at a velocity, which hold no target from then on.
    void releasePosition(const std::array<double, 3> &velocity);
    void releaseAttitude(const std::array<double, 3> &velocity);

    // Target of an axis, or its current value if none. z is altitude above the bottom while commanded_altitude.
    double positionTarget(std::size_t axis) const;
    double attitudeTarget(std::size_t axis) const;

    // x, y and yaw in odom at `stamp` (e.g. a camera frame), interpolated from recent odometry; nullopt if outside it.
    std::optional<std::array<double, 3>> horizontalPoseAt(const rclcpp::Time &stamp) const;

    // Callbacks run on the executor thread and execute() ticks the tree on another, so the state below is only touched
    // under state_mutex (held for each tick). `killed` is atomic for activate(), which polls it outside a tick.
    std::atomic<bool> killed{true};
    std::atomic<bool> armed{false};
    std::array<double, 12> control_errors = {};
    std::array<std::uint64_t, 12> control_error_updates = {};
    // From odometry/filtered, in odom (ENU, z up): position, then roll, pitch, yaw.
    std::array<double, 3> measured_pos = {};
    std::array<double, 3> measured_att = {};
    // Targets last sent to sub_control, in odom; NaN on an axis holding none (at a velocity, or unset since unkill).
    std::array<double, 3> commanded_pos = UNSET;
    std::array<double, 3> commanded_att = UNSET;
    bool commanded_altitude = false;  // commanded_pos[2] is an altitude
    // Last sent linear velocity (along the heading) and rotation rates; zero on an axis holding a target or stopping.
    std::array<double, 3> last_velocity_setpoint = {};
    std::array<double, 3> last_angvel_setpoint = {};

   private:
    static constexpr std::array<double, 3> UNSET = {std::numeric_limits<double>::quiet_NaN(),
                                                    std::numeric_limits<double>::quiet_NaN(),
                                                    std::numeric_limits<double>::quiet_NaN()};

    struct PoseSample {
        rclcpp::Time stamp;
        std::array<double, 3> pose;  // x, y, yaw
    };
    // Last few seconds of odometry, oldest first.
    std::deque<PoseSample> pose_history;

    std::mutex state_mutex;
    // Released-to-killed transitions, so execute() sees a kill shorter than a tick. Guarded by state_mutex.
    std::uint64_t kill_count = 0;
    std::atomic<bool> interrupted{false};

    // One topic for every motion command, so they arrive in order.
    SetpointPublisher::SharedPtr setpoint_publisher;
    // The id of the last command control/error said sub_control rejected, so it is reported once.
    std::uint64_t reported_rejection = 0;

    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr kill_sub;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr armed_sub;
    rclcpp::Subscription<sub_control_interfaces::msg::Error>::SharedPtr control_error_sub;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odometry_sub;
    std::unique_ptr<VisionClient> vision_client;
    std::unique_ptr<tf2_ros::Buffer> tf_buffer;
    std::unique_ptr<tf2_ros::StaticTransformListener> tf_listener;

    // Null if groot_port is 0 or taken. Declared before `tree` so it still sees the halt ~Tree does.
    std::unique_ptr<BT::Groot2Publisher> groot_publisher;

    // Built by load_mission() so XML mistakes surface at launch. Last, so it is destroyed first: ~Tree halts running
    // nodes, which use the members above.
    std::optional<BT::Tree> tree;
};
