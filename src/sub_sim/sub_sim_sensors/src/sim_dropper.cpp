#include "sub_sim_sensors/sim_dropper.hpp"

#include <chrono>
#include <format>
#include <memory>

#include "rclcpp_components/register_node_macro.hpp"

using namespace std::chrono_literals;

namespace sub_sim_sensors {

namespace {
constexpr double OPEN_ANGLE = 1.5;    // [rad]
constexpr auto OPENING_TIME = 200ms;  // until the gate has turned past the ball
}  // namespace

SimDropper::SimDropper(const rclcpp::NodeOptions& options) : Node("sim_dropper", options) {
    joint_name_ = this->declare_parameter<std::string>("joint_name", "dropper_joint");
    for (size_t i = 0; i < balls_.size(); ++i) {
        balls_[i].glue = this->create_client<SetBool>(std::format("sim/dropper_ball_{}/glue", i));
    }
    joint_setpoint_pub_ = this->create_publisher<sensor_msgs::msg::JointState>("sim/joint_setpoints", 10);
    set_dropper_srv_ = this->create_service<SetDropper>(
        "set_dropper",
        [this](const std::shared_ptr<rmw_request_id_t> header, const std::shared_ptr<SetDropper::Request> request) {
            set_dropper_callback(*header, *request);
        });
}

void SimDropper::set_dropper_callback(const rmw_request_id_t& header, const SetDropper::Request& request) {
    const size_t id = request.dropper_id;
    if (id >= balls_.size()) {
        Servo::respond(set_dropper_srv_, header, false, std::format("no dropper {}", id));
        return;
    }
    sensor_msgs::msg::JointState setpoint;
    setpoint.header.stamp = this->now();
    setpoint.name = {joint_name_};
    setpoint.position = {request.open ? OPEN_ANGLE : 0.0};
    joint_setpoint_pub_->publish(setpoint);
    if (request.open && balls_[id].held) {
        servo_.after(OPENING_TIME, [this, id, header]() { release(id, header); });
        return;
    }
    servo_.after(Servo::SERVO_TIME, [this, id, header, open = request.open]() {
        Servo::respond(set_dropper_srv_, header, true, std::format("dropper {} {}", id, open ? "opened" : "closed"));
    });
}

void SimDropper::release(size_t id, const rmw_request_id_t& header) {
    if (!balls_[id].glue->service_is_ready()) {
        Servo::respond(set_dropper_srv_, header, false, "the simulator does not offer the ball's glue: is it running?");
        return;
    }
    auto let_go = std::make_shared<SetBool::Request>();
    let_go->data = false;
    balls_[id].glue->async_send_request(let_go, [this, id, header](rclcpp::Client<SetBool>::SharedFuture future) {
        const auto result = future.get();
        if (!result->success) {
            Servo::respond(set_dropper_srv_, header, false, "the ball's glue holds: " + result->message);
            return;
        }
        balls_[id].held = false;
        RCLCPP_INFO(this->get_logger(), "dropper %zu let go of its ball", id);
        servo_.after(Servo::SERVO_TIME - OPENING_TIME, [this, id, header]() {
            Servo::respond(set_dropper_srv_, header, true, std::format("dropper {} opened", id));
        });
    });
}

}  // namespace sub_sim_sensors

RCLCPP_COMPONENTS_REGISTER_NODE(sub_sim_sensors::SimDropper)
