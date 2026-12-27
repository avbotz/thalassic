#include "sub_sim_sensors/sim_torpedo_launcher.hpp"

#include <array>
#include <format>

#include "rclcpp_components/register_node_macro.hpp"

namespace sub_sim_sensors {

namespace {
// [rad] from closed, by tube: the firmware's 350 and 900 us, at a hobby servo's 10 us per degree.
constexpr std::array OPEN_ANGLES{0.61, 1.57};
}  // anonymous namespace

SimTorpedoLauncher::SimTorpedoLauncher(const rclcpp::NodeOptions& options)
    : Node("sim_torpedo_launcher", options),
      servo_(*this, {this->declare_parameter<std::string>("joint_name", "shooter_joint")}) {
    launch_srv_ = this->create_service<LaunchTorpedo>(
        "launch_torpedo",
        [this](const std::shared_ptr<rmw_request_id_t> header, const std::shared_ptr<LaunchTorpedo::Request> request) {
            launch_callback(header, *request);
        });
}

void SimTorpedoLauncher::launch_callback(const std::shared_ptr<rmw_request_id_t>& header,
                                         const LaunchTorpedo::Request& request) {
    const size_t id = request.torpedo_id;
    if (id >= OPEN_ANGLES.size()) {
        Servo::respond(launch_srv_, header, false, std::format("no torpedo {}", id));
        return;
    }
    if (request.open && id == 1 && torpedo_0_loaded_) {
        Servo::respond(launch_srv_, header, false,
                       "torpedo 0 is still loaded, and opening tube 1 would release both: fire 0 first");
        return;
    }
    if (request.open) {
        torpedo_0_loaded_ = false;
    }
    servo_.turn({request.open ? OPEN_ANGLES[id] : 0.0}, launch_srv_, header,
                std::format("torpedo {} {}", id, request.open ? "opened" : "closed"));
}

}  // namespace sub_sim_sensors

RCLCPP_COMPONENTS_REGISTER_NODE(sub_sim_sensors::SimTorpedoLauncher)
