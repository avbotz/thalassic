#include "sub_sim_sensors/sim_torpedo_launcher.hpp"

#include <chrono>
#include <cmath>
#include <format>
#include <stdexcept>

#include "rclcpp_components/register_node_macro.hpp"

using namespace std::chrono_literals;

namespace {
constexpr auto OPENING_TIME = 200ms;  // for the servo to turn as far as the tube
}  // anonymous namespace

SimTorpedoLauncher::SimTorpedoLauncher(const rclcpp::NodeOptions& options) : Node("sim_torpedo_launcher", options) {
    // [N], for the 0.1 s after which the actuator's watchdog in layout.scn.j2 ends it. Drag stops the 16 g torpedo
    // after about 1.7 m, and range grows only with the log of the impulse.
    launch_force_ = this->declare_parameter("launch_force", 2.5);
    if (!std::isfinite(launch_force_) || launch_force_ <= 0.0) {
        throw std::invalid_argument("launch_force must be positive");
    }
    for (size_t i = 0; i < tubes_.size(); ++i) {
        tubes_[i].force = this->create_publisher<std_msgs::msg::Float64>(std::format("sim/torpedo_{}/force", i), 10);
        tubes_[i].glue = this->create_client<SetBool>(std::format("sim/torpedo_{}/glue", i));
    }
    launch_srv_ = this->create_service<LaunchTorpedo>(
        "launch_torpedo",
        [this](const std::shared_ptr<rmw_request_id_t> header, const std::shared_ptr<LaunchTorpedo::Request> request) {
            launch_callback(*header, *request);
        });
}

void SimTorpedoLauncher::launch_callback(const rmw_request_id_t& header, const LaunchTorpedo::Request& request) {
    const size_t id = request.torpedo_id;
    if (id >= tubes_.size()) {
        Servo::respond(launch_srv_, header, false, std::format("no torpedo {}", id));
        return;
    }
    if (request.open && id == 1 && tubes_[0].loaded) {
        // sub_low refuses it too: the one shooter servo passes tube 0 on its way to tube 1.
        Servo::respond(launch_srv_, header, false,
                       "torpedo 0 is still loaded, and opening tube 1 would release both: fire 0 first");
        return;
    }
    if (request.open && tubes_[id].loaded) {
        if (!tubes_[id].glue->service_is_ready()) {
            Servo::respond(launch_srv_, header, false,
                           "the simulator does not offer the torpedo's glue: is it running?");
            return;
        }
        tubes_[id].loaded = false;
        servo_.after(OPENING_TIME, [this, id, header]() { release(id, header); });
        return;
    }
    // Closing a tube or opening an empty one moves the servo and nothing else.
    servo_.after(Servo::SERVO_TIME, [this, id, header, open = request.open]() {
        Servo::respond(launch_srv_, header, true, std::format("torpedo {} {}", id, open ? "opened" : "closed"));
    });
}

void SimTorpedoLauncher::release(size_t id, const rmw_request_id_t& header) {
    auto let_go = std::make_shared<SetBool::Request>();
    let_go->data = false;
    tubes_[id].glue->async_send_request(let_go, [this, id, header](rclcpp::Client<SetBool>::SharedFuture future) {
        const auto result = future.get();
        if (!result->success) {
            Servo::respond(launch_srv_, header, false, "the torpedo's glue holds: " + result->message);
            return;
        }
        std_msgs::msg::Float64 force;
        force.data = launch_force_;
        tubes_[id].force->publish(force);
        RCLCPP_INFO(this->get_logger(), "torpedo %zu launched", id);
        servo_.after(Servo::SERVO_TIME - OPENING_TIME, [this, id, header]() {
            Servo::respond(launch_srv_, header, true, std::format("torpedo {} opened", id));
        });
    });
}

RCLCPP_COMPONENTS_REGISTER_NODE(SimTorpedoLauncher)
