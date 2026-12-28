#include "sub_mission/mission.hpp"

#include "tf2/exceptions.hpp"
#include "tf2/time.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

namespace sub_mission {

Mission::Mission(rclcpp::Node& node)
    : vehicle(node),
      launch_torpedo(node.create_client<LaunchTorpedo>("launch_torpedo")),
      set_dropper(node.create_client<SetDropper>("set_dropper")),
      set_grabber(node.create_client<SetGrabber>("set_grabber")),
      logger(node.get_logger()),
      focus_publisher_(
          node.create_publisher<sub_vision_interfaces::msg::Focus>("vision/focus", rclcpp::QoS(1).transient_local())),
      tf_listener_(tf_buffer_, {node}, false) {}

void Mission::forget_last_run() {
    vehicle.begin_anew();
    surroundings.clear();
    tasks = {};
    payload.reset();
    began_.reset();
}

void Mission::begin(const MissionParameters& parameters, const MissionClock::time_point began) {
    parameters_ = parameters;
    measures_ = parameters.measures();
    surroundings.set_solids(parameters.solids());
    vehicle.keep_between(parameters.floor, parameters.ceiling);
    began_ = began;
}

void Mission::write_down(RunRecord& record) const {
    record.odom = vehicle.odom();
    record.tasks = tasks.records();
    record.spent = payload.spent();
    record.bumps = surroundings.bumps();
    record.way = surroundings.way();
}

void Mission::take_over(const RunRecord& record) {
    vehicle.restore_odom(record.odom);
    tasks.take_over(record.tasks);
    payload.reset(record.spent);
    surroundings.restore(record.bumps, record.way);
}

double Mission::elapsed() const { return began_ ? to_seconds(MissionClock::unpaused() - *began_) : 0.0; }

std::string Mission::left_role() const {
    const Prop* gate = surroundings.prop("gate");
    if (const std::string read = gate != nullptr ? left_panel(*gate) : ""; !read.empty()) {
        return read;
    }
    return !parameters_.left_role.empty() ? parameters_.left_role : gate != nullptr ? label(*gate, "left_role") : "";
}

const tf2::Transform* Mission::tool(const std::string& name) {
    if (const auto known = tools_.find(name); known != tools_.end()) {
        return &known->second;
    }
    // Frames share the robot's prefix, marlin_v3/.
    const std::string& base = vehicle.base_frame();
    try {
        const std::string frame = base.substr(0, base.rfind('/') + 1) + name;
        tf2::Transform transform;
        tf2::fromMsg(tf_buffer_.lookupTransform(base, frame, tf2::TimePointZero).transform, transform);
        return &tools_.emplace(name, transform).first->second;
    } catch (const tf2::TransformException& error) {
        RCLCPP_ERROR(logger, "No %s on the vehicle: %s", name.c_str(), error.what());
        return nullptr;
    }
}

void Mission::focus(const std::vector<std::string>& props) {
    focused_ = props;
    sub_vision_interfaces::msg::Focus msg;
    msg.props = props;
    focus_publisher_->publish(msg);
}

void Mission::collect_answers() {
    if (payload.collect_answers()) {
        report();
    }
}

}
