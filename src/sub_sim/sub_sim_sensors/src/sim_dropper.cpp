#include "sub_sim_sensors/sim_dropper.hpp"

#include <cmath>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>

#include "rclcpp_components/register_node_macro.hpp"

SimDropper::SimDropper(const rclcpp::NodeOptions& options) : Node("sim_dropper", options) {
    joint_name_ = this->declare_parameter<std::string>("joint_name", "dropper_joint");
    open_position_ = this->declare_parameter<double>("open_position", 1.5);
    release_angle_ = this->declare_parameter<double>("release_angle", 1.0);
    if (!(release_angle_ > 0.0) || !(std::abs(open_position_) > release_angle_)) {
        throw std::invalid_argument("open_position must be further than release_angle, which must be positive");
    }

    for (size_t i = 0; i < balls_.size(); ++i) {
        balls_[i].glue = this->create_client<SetBool>(std::format("sim/dropper_ball_{}/glue", i));
    }
    joint_setpoint_pub_ = this->create_publisher<sensor_msgs::msg::JointState>("sim/joint_setpoints", 10);
    joint_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        "sim/joint_states", 10, [this](const sensor_msgs::msg::JointState& msg) { joint_state_callback(msg); });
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
    // Closing before the gate has turned far enough keeps the ball.
    opening_.reset();
    if (request.open) {
        opening_ = id;
    }
    sensor_msgs::msg::JointState setpoint;
    setpoint.header.stamp = this->now();
    setpoint.name = {joint_name_};
    setpoint.position = {request.open ? open_position_ : 0.0};
    joint_setpoint_pub_->publish(setpoint);
    servo_.after(Servo::SERVO_TIME, [this, id, header, open = request.open]() {
        Servo::respond(set_dropper_srv_, header, true, std::format("dropper {} {}", id, open ? "opened" : "closed"));
    });
}

void SimDropper::joint_state_callback(const sensor_msgs::msg::JointState& msg) {
    if (!opening_) {
        return;
    }
    for (size_t i = 0; i < msg.name.size() && i < msg.position.size(); ++i) {
        if (msg.name[i] == joint_name_ && std::abs(msg.position[i]) >= release_angle_) {
            const size_t id = *opening_;
            opening_.reset();
            if (balls_[id].held) {
                release(id);
            }
            return;
        }
    }
}

void SimDropper::release(size_t id) {
    Ball& ball = balls_[id];
    if (!ball.glue->service_is_ready()) {
        RCLCPP_ERROR(this->get_logger(), "dropper %zu: the simulator does not offer the ball's glue", id);
        return;
    }
    ball.held = false;
    auto let_go = std::make_shared<SetBool::Request>();
    let_go->data = false;
    ball.glue->async_send_request(let_go, [this, id](rclcpp::Client<SetBool>::SharedFuture future) {
        const auto result = future.get();
        if (result->success) {
            RCLCPP_INFO(this->get_logger(), "dropper %zu let go of its ball", id);
        } else {
            RCLCPP_ERROR(this->get_logger(), "dropper %zu: the ball's glue holds: %s", id, result->message.c_str());
        }
    });
}

RCLCPP_COMPONENTS_REGISTER_NODE(SimDropper)
