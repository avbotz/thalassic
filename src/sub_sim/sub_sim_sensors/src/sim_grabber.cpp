#include "sub_sim_sensors/sim_grabber.hpp"

#include <memory>
#include <string>

#include "rclcpp_components/register_node_macro.hpp"

namespace sub_sim_sensors {

namespace {
constexpr double CLOSED_ANGLE = 1.45;  // [rad] of the left jaw, the right one's is the negative: where the claws meet
}  // anonymous namespace

SimGrabber::SimGrabber(const rclcpp::NodeOptions& options)
    : Node("sim_grabber", options),
      servo_(*this, {this->declare_parameter<std::string>("left_joint", "left_grabber_joint"),
                     this->declare_parameter<std::string>("right_joint", "right_grabber_joint")}) {
    set_grabber_srv_ = this->create_service<SetGrabber>(
        "set_grabber",
        [this](const std::shared_ptr<rmw_request_id_t> header, const std::shared_ptr<SetGrabber::Request> request) {
            const double angle = request->open ? 0.0 : CLOSED_ANGLE;
            servo_.turn({angle, -angle}, set_grabber_srv_, header, request->open ? "grabber opened" : "grabber closed");
        });
}

}  // namespace sub_sim_sensors

RCLCPP_COMPONENTS_REGISTER_NODE(sub_sim_sensors::SimGrabber)
