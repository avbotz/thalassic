#include "sub_sim_drivers/sim_sub_low.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <memory>

#include <rclcpp_components/register_node_macro.hpp>

using namespace std::chrono_literals;

namespace sub_sim_drivers {

namespace {

// Released once the other nodes have started.
constexpr auto KILLED_AT_START = 6s;
constexpr auto ESC_STARTUP = 3s;

constexpr double MAX_COMMAND = 1.0;
constexpr double COMMAND_TIMEOUT = 0.5;  // [s]

constexpr auto SERVO_TIME = 1s;
// [rad] from closed: the firmware's pulses (tubes 350 and 900 us, droppers 450 us) at a hobby servo's 10 us per degree.
constexpr std::array TUBE_OPEN{0.61, 1.57};
constexpr std::array DROPPER_OPEN{-0.785, 0.785};
constexpr double GRABBER_CLOSED = 1.45;  // [rad] of the left jaw, where the claws meet

constexpr double PASCALS_PER_METRE = 1000.0 * 9.81;

sub_serial_drivers::DepthPublisher::Settings depth_settings(const sim_sub_low::Params& params) {
    return {params.depth_frame_id, params.depth_child_frame_id, params.depth_sensor_position, params.depth_z_variance};
}

}

SimSubLow::SimSubLow(const rclcpp::NodeOptions& options)
    : Node("sim_sub_low", options),
      param_listener_(get_node_parameters_interface(), get_logger()),
      robot_(param_listener_.get_params().robot),
      depth_(*this, depth_settings(param_listener_.get_params())) {
    kill_pub_ = create_publisher<std_msgs::msg::Bool>("kill_switch", rclcpp::QoS(1).transient_local());
    kill_request_sub_ = create_subscription<std_msgs::msg::Bool>(
        "sim/kill_switch", 10, [this](const std_msgs::msg::Bool& msg) { handle_kill_request(msg.data); });
    publish_kill(true);
    release_after(KILLED_AT_START);

    thruster_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("sim/thruster_setpoints", 10);
    thruster_sub_ = create_subscription<ThrusterCommand>("control/thrusters", rclcpp::QoS(1).best_effort(),
                                                         [this](const ThrusterCommand& msg) { drive_thrusters(msg); });
    thruster_watchdog_ = create_timer(100ms, [this]() { stop_forgotten_thrusters(); });

    joint_pub_ = create_publisher<sensor_msgs::msg::JointState>("sim/joint_setpoints", 10);
    serve<LaunchTorpedo>("launch_torpedo", [this](const auto&... call) { launch_torpedo(call...); });
    serve<SetDropper>("set_dropper", [this](const auto&... call) { set_dropper(call...); });
    serve<SetGrabber>("set_grabber", [this](const auto&... call) { set_grabber(call...); });

    pressure_sub_ = create_subscription<sensor_msgs::msg::FluidPressure>(
        "sim/pressure", 5, [this](const sensor_msgs::msg::FluidPressure& msg) {
            depth_.publish(msg.fluid_pressure / PASCALS_PER_METRE, msg.header.stamp);
        });
}

void SimSubLow::handle_kill_request(bool kill) {
    if (!started_up_) {
        return;
    }
    release_timer_->cancel();
    if (kill) {
        publish_kill(true);
    } else {
        release_after(ESC_STARTUP);
    }
}

void SimSubLow::release_after(std::chrono::seconds delay) {
    release_timer_ = create_timer(delay, [this]() {
        release_timer_->cancel();
        started_up_ = true;
        publish_kill(false);
    });
}

void SimSubLow::publish_kill(bool killed) {
    kill_pub_->publish(std_msgs::msg::Bool().set__data(killed));
    RCLCPP_INFO(get_logger(), "kill switch %s", killed ? "ON" : "OFF");
}

void SimSubLow::drive_thrusters(const ThrusterCommand& msg) {
    const rclcpp::Time stamp(msg.header.stamp);
    const double age = (now() - stamp).seconds();
    if (age > COMMAND_TIMEOUT) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, "ignoring a thruster command %.2f s old", age);
        return;
    }
    if (!std::ranges::all_of(msg.command, [](double command) { return std::isfinite(command); })) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000,
                              "thruster commands are not all finite: stopping those thrusters");
    }
    const std::vector<double> effectiveness = param_listener_.get_params().effectiveness;
    // The simulator waits for every command (its max_setpoint_age).
    std_msgs::msg::Float64MultiArray setpoints;
    for (size_t i = 0; i < msg.command.size(); ++i) {
        const double command = std::isfinite(msg.command[i]) ? msg.command[i] : 0.0;
        setpoints.data.push_back(effectiveness[i] * std::clamp(command, -MAX_COMMAND, MAX_COMMAND));
    }
    last_command_ = stamp;
    thruster_pub_->publish(setpoints);
}

void SimSubLow::stop_forgotten_thrusters() {
    if (!last_command_ || (now() - *last_command_).seconds() <= COMMAND_TIMEOUT) {
        return;
    }
    RCLCPP_ERROR(get_logger(), "no thruster commands for %.1f s: stopping all thrusters", COMMAND_TIMEOUT);
    last_command_.reset();
    std_msgs::msg::Float64MultiArray stop;
    stop.data.assign(ThrusterCommand().command.size(), 0.0);
    thruster_pub_->publish(stop);
}

template <class Service>
void SimSubLow::serve(const std::string& name,
                      std::function<void(const typename Service::Request&, const Answer&)> handle) {
    services_.push_back(
        create_service<Service>(name, [handle](const std::shared_ptr<rclcpp::Service<Service>> service,
                                               const std::shared_ptr<rmw_request_id_t> header,
                                               const std::shared_ptr<typename Service::Request> request) {
            handle(*request, [service, header](bool success, const std::string& message) {
                typename Service::Response response;
                response.success = success;
                response.message = message;
                service->send_response(*header, response);
            });
        }));
}

void SimSubLow::launch_torpedo(const LaunchTorpedo::Request& request, const Answer& answer) {
    const size_t id = request.torpedo_id;
    if (id >= TUBE_OPEN.size()) {
        answer(false, std::format("no torpedo {}", id));
        return;
    }
    if (request.open && id == 1 && torpedo_0_loaded_) {
        answer(false, "torpedo 0 is still loaded, and opening tube 1 would release both: fire 0 first");
        return;
    }
    torpedo_0_loaded_ = torpedo_0_loaded_ && !request.open;
    turn_servos({{"shooter_joint", request.open ? TUBE_OPEN[id] : 0.0}},
                std::format("torpedo {} {}", id, request.open ? "opened" : "closed"), answer);
}

void SimSubLow::set_dropper(const SetDropper::Request& request, const Answer& answer) {
    const size_t id = request.dropper_id;
    if (id >= DROPPER_OPEN.size()) {
        answer(false, std::format("no dropper {}", id));
        return;
    }
    turn_servos({{"dropper_joint", request.open ? DROPPER_OPEN[id] : 0.0}},
                std::format("dropper {} {}", id, request.open ? "opened" : "closed"), answer);
}

void SimSubLow::set_grabber(const SetGrabber::Request& request, const Answer& answer) {
    const double angle = request.open ? 0.0 : GRABBER_CLOSED;
    turn_servos({{"left_grabber_joint", angle}, {"right_grabber_joint", -angle}},
                request.open ? "grabber opened" : "grabber closed", answer);
}

void SimSubLow::turn_servos(const std::map<std::string, double>& angles, const std::string& done,
                            const Answer& answer) {
    sensor_msgs::msg::JointState setpoint;
    setpoint.header.stamp = now();
    for (const auto& [joint, angle] : angles) {
        setpoint.name.push_back(robot_ + "/" + joint);
        setpoint.position.push_back(angle);
    }
    joint_pub_->publish(setpoint);

    moves_.remove_if([](const auto& timer) { return timer->is_canceled(); });
    moves_.push_back(create_timer(SERVO_TIME, [answer, done](rclcpp::TimerBase& timer) {
        timer.cancel();
        answer(true, done);
    }));
}

}

RCLCPP_COMPONENTS_REGISTER_NODE(sub_sim_drivers::SimSubLow)
