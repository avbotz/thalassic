#include "sub_sim_sensors/sim_dropper.hpp"

#include <array>
#include <format>

#include "rclcpp_components/register_node_macro.hpp"

namespace sub_sim_sensors {

namespace {
// [rad] from closed, by dropper: the firmware's 450 us either way, at a hobby servo's 10 us per degree.
constexpr std::array OPEN_ANGLES{-0.785, 0.785};
}  // anonymous namespace

SimDropper::SimDropper(const rclcpp::NodeOptions& options)
    : Node("sim_dropper", options),
      servo_(*this, {this->declare_parameter<std::string>("joint_name", "dropper_joint")}) {
    set_dropper_srv_ = this->create_service<SetDropper>(
        "set_dropper",
        [this](const std::shared_ptr<rmw_request_id_t> header, const std::shared_ptr<SetDropper::Request> request) {
            set_dropper_callback(header, *request);
        });
}

void SimDropper::set_dropper_callback(const std::shared_ptr<rmw_request_id_t>& header,
                                      const SetDropper::Request& request) {
    const size_t id = request.dropper_id;
    if (id >= OPEN_ANGLES.size()) {
        Servo::respond(set_dropper_srv_, header, false, std::format("no dropper {}", id));
        return;
    }
    servo_.turn({request.open ? OPEN_ANGLES[id] : 0.0}, set_dropper_srv_, header,
                std::format("dropper {} {}", id, request.open ? "opened" : "closed"));
}

}  // namespace sub_sim_sensors

RCLCPP_COMPONENTS_REGISTER_NODE(sub_sim_sensors::SimDropper)
