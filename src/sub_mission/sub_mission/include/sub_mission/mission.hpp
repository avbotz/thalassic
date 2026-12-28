#pragma once

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sub_driver_interfaces/srv/launch_torpedo.hpp"
#include "sub_driver_interfaces/srv/set_dropper.hpp"
#include "sub_driver_interfaces/srv/set_grabber.hpp"
#include "sub_mission/checkpoint.hpp"
#include "sub_mission/mission_clock.hpp"
#include "sub_mission/parameters.hpp"
#include "sub_mission/payload.hpp"
#include "sub_mission/surroundings.hpp"
#include "sub_mission/tasks.hpp"
#include "sub_mission/vehicle.hpp"
#include "sub_vision_interfaces/msg/focus.hpp"
#include "tf2/LinearMath/Transform.hpp"
#include "tf2/buffer_core.hpp"
#include "tf2_ros/transform_listener.hpp"

namespace sub_mission {

class Mission {
   public:
    using LaunchTorpedo = sub_driver_interfaces::srv::LaunchTorpedo;
    using SetDropper = sub_driver_interfaces::srv::SetDropper;
    using SetGrabber = sub_driver_interfaces::srv::SetGrabber;

    explicit Mission(rclcpp::Node& node);

    void forget_last_run();
    void begin(const MissionParameters& parameters, MissionClock::time_point began);

    void write_down(RunRecord& record) const;
    void take_over(const RunRecord& record);

    const MissionParameters& parameters() const { return parameters_; }
    double measure(const std::string& name) const { return measures_.at(name); }  // [m]
    double elapsed() const;                                                       // [s]
    double time_left() const { return parameters_.run_time - elapsed(); }

    // Left as seen from the start; empty if unknown.
    std::string left_role() const;
    // Null if /tf_static has none.
    const tf2::Transform* tool(const std::string& name);

    // Names, or prefixes ending in *.
    void focus(const std::vector<std::string>& props);
    const std::vector<std::string>& focused() const { return focused_; }

    void collect_answers();

    Vehicle vehicle;
    Surroundings surroundings;
    TaskLog tasks;
    Payload payload;
    rclcpp::Client<LaunchTorpedo>::SharedPtr launch_torpedo;
    rclcpp::Client<SetDropper>::SharedPtr set_dropper;
    rclcpp::Client<SetGrabber>::SharedPtr set_grabber;
    const rclcpp::Logger logger;
    // The next line may bring the node down.
    std::function<void()> report = [] {};

   private:
    MissionParameters parameters_;
    std::map<std::string, double> measures_;
    std::optional<MissionClock::time_point> began_;
    std::vector<std::string> focused_;
    std::map<std::string, tf2::Transform> tools_;
    rclcpp::Publisher<sub_vision_interfaces::msg::Focus>::SharedPtr focus_publisher_;
    tf2::BufferCore tf_buffer_;
    tf2_ros::StaticTransformListener tf_listener_;
};

}
