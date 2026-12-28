#include "sub_serial_drivers/sub_low.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <fstream>
#include <system_error>
#include <type_traits>
#include <utility>

#include <unistd.h>

#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <diagnostic_updater/update_functions.hpp>
#include <rclcpp_components/register_node_macro.hpp>

using namespace std::chrono_literals;

namespace sub_serial_drivers {

namespace {

using diagnostic_msgs::msg::DiagnosticStatus;
using sub_driver_interfaces::srv::LaunchTorpedo;
using sub_driver_interfaces::srv::SetDropper;
using sub_driver_interfaces::srv::SetGrabber;
using RequestHeader = std::shared_ptr<rmw_request_id_t>;

constexpr int TORPEDOES = 2;
constexpr int DROPPERS = 2;
constexpr auto SERVO_TIME = 1s;
constexpr auto DEPTH_LIFETIME = 5s;
constexpr double BOARD_TIMEOUT = 1.0;         // [s]
constexpr double NOTABLE_ZERO_CHANGE = 0.05;  // [m]
const std::string STOP = maritime::thruster_frame({});

struct Memory {
    SteadyTime heard;
    maritime::State state;
    KillWatch kill;
    double depth_zero;
};
static_assert(std::is_trivially_copyable_v<Memory>);

std::filesystem::path memory_path(std::string device) {
    std::ranges::replace(device, '/', '.');
    return std::format("/dev/shm/sub_low{}.{}", device, getuid());
}

template <class Service>
auto respond_to(const std::shared_ptr<rclcpp::Service<Service>>& service, const RequestHeader& header) {
    return [service, header](bool success, const std::string& message) {
        typename Service::Response response;
        response.success = success;
        response.message = message;
        service->send_response(*header, response);
    };
}

bool all_zero(const std::array<double, maritime::NUM_THRUSTERS>& command) {
    return std::ranges::all_of(command, [](double c) { return c == 0.0; });
}

}

SubLow::SubLow(const rclcpp::NodeOptions& options)
    : SerialNode("sub_low", options, '\0'),
      params_(sub_low::ParamListener(get_node_parameters_interface(), get_logger()).get_params()),
      memory_(memory_path(get_parameter("device").as_string())),
      depth_publisher_(*this, {params_.depth_frame_id, params_.depth_child_frame_id, params_.depth_sensor_position,
                               params_.depth_z_variance}) {
    recall();
    kill_pub_ = create_publisher<std_msgs::msg::Bool>("kill_switch", rclcpp::QoS(1).transient_local());
    thruster_sub_ = create_subscription<sub_control_interfaces::msg::ThrusterCommand>(
        "control/thrusters", rclcpp::QoS(1).best_effort(),
        [this](const sub_control_interfaces::msg::ThrusterCommand& msg) { thrusters_callback(msg); });
    launch_torpedo_srv_ = create_service<LaunchTorpedo>(
        "launch_torpedo", [this](const rclcpp::Service<LaunchTorpedo>::SharedPtr service, const RequestHeader header,
                                 const LaunchTorpedo::Request::SharedPtr request) {
            actuate(maritime::TORPEDO, "torpedo", request->torpedo_id, request->open, respond_to(service, header));
        });
    set_dropper_srv_ = create_service<SetDropper>(
        "set_dropper", [this](const rclcpp::Service<SetDropper>::SharedPtr service, const RequestHeader header,
                              const SetDropper::Request::SharedPtr request) {
            actuate(maritime::DROPPER, "dropper", request->dropper_id, request->open, respond_to(service, header));
        });
    set_grabber_srv_ = create_service<SetGrabber>(
        "set_grabber", [this](const rclcpp::Service<SetGrabber>::SharedPtr service, const RequestHeader header,
                              const SetGrabber::Request::SharedPtr request) {
            move_servo(maritime::grabber_frame(request->open), request->open ? "grabber opened" : "grabber closed",
                       respond_to(service, header));
        });
    answer_timer_ = create_wall_timer(50ms, [this]() { answer_moved(); });

    diagnostics_->setHardwareID("maritime");
    diagnostics_->add("board", this, &SubLow::diagnose_board);
    kill_diagnostic_ = std::make_unique<diagnostic_updater::HeaderlessTopicDiagnostic>("kill_switch", *diagnostics_,
                                                                                       min_rate(maritime::STATE_RATE));
    depth_diagnostic_ = std::make_unique<diagnostic_updater::HeaderlessTopicDiagnostic>("odometry/depth", *diagnostics_,
                                                                                        min_rate(maritime::STATE_RATE));
    command_diagnostic_ = std::make_unique<diagnostic_updater::TopicDiagnostic>(
        "control/thrusters", *diagnostics_, min_rate(1.0 / maritime::COMMAND_WATCHDOG),
        diagnostic_updater::TimeStampStatusParam(-1.0, params_.command_timeout), get_clock());
}

SubLow::~SubLow() {
    write(STOP);
    std::error_code error;
    std::filesystem::remove(memory_, error);
}

void SubLow::on_connect() {
    write(STOP);
    reconnected_ = true;
    fail_moves("the link to the board dropped before the servo had moved");
}

void SubLow::remember() const {
    const Memory memory{*heard_, *state_, kill_, depth_.zero()};
    const std::filesystem::path next = memory_.string() + ".new";
    if (std::ofstream(next, std::ios::binary).write(reinterpret_cast<const char*>(&memory), sizeof memory).flush()) {
        std::error_code error;
        std::filesystem::rename(next, memory_, error);
    }
}

void SubLow::recall() {
    Memory last;
    if (!std::ifstream(memory_, std::ios::binary).read(reinterpret_cast<char*>(&last), sizeof last)) {
        return;
    }
    heard_ = last.heard;
    state_ = last.state;
    kill_ = last.kill;
    depth_ = DepthZero(last.depth_zero);
    RCLCPP_WARN(get_logger(), "started in place of one that crashed, which last heard the board %s",
                since(heard_).c_str());
}

bool SubLow::handle_record(std::string_view record) {
    const auto state = maritime::parse_state(record);
    if (!state) {
        return false;
    }
    handle_state(*state);
    heard_ = std::chrono::steady_clock::now();
    reconnected_ = false;
    if (state_) {
        remember();
    }
    return true;
}

void SubLow::handle_state(const maritime::State& state) {
    if (state.protocol != maritime::PROTOCOL) {
        if (state.protocol != board_protocol_) {
            RCLCPP_ERROR(get_logger(),
                         "the board speaks protocol %d, not %d: flash maritime, or the thrusters will not move",
                         state.protocol, maritime::PROTOCOL);
        }
        board_protocol_ = state.protocol;
        return;
    }
    board_protocol_ = state.protocol;
    follow_board(state);
    if (state.depth) {
        publish_depth(state);  // first, as whoever hears of a release goes by this depth
    }
    publish_kill_switch();
    tend_tubes(state);
    state_ = state;
}

void SubLow::follow_board(const maritime::State& state) {
    if (!state_) {
        kill_.update(state, 0ns);
        return;
    }
    const auto elapsed = std::chrono::steady_clock::now() - *heard_;
    const BoardStep step = board_step(*state_, state, elapsed, reconnected_);
    if (step.restarted) {
        ++board_restarts_;
        RCLCPP_ERROR(get_logger(), "the board restarted (uptime %u ms, was %u ms)", state.uptime_ms, state_->uptime_ms);
        depth_.board_restarted(elapsed > DEPTH_LIFETIME);
    }
    if (kill_.update(state, step.silence)) {
        RCLCPP_ERROR(get_logger(),
                     "nothing from the board for %.1f s, in which the kill switch may have been engaged and released: "
                     "killed until that is done again",
                     kill_.missed()->count());
    }
    log_errors(*state_, state);
}

void SubLow::log_errors(const maritime::State& last, const maritime::State& next) const {
    if (next.stops > last.stops) {
        RCLCPP_ERROR(get_logger(), "no thruster commands reached the board for %g s: it stopped the thrusters",
                     maritime::COMMAND_WATCHDOG);
    }
    if (next.rx_errors > last.rx_errors) {
        RCLCPP_ERROR(get_logger(), "the board dropped %u frames from sub_low", next.rx_errors - last.rx_errors);
    }
}

void SubLow::publish_kill_switch() {
    kill_pub_->publish(std_msgs::msg::Bool().set__data(kill_.killed()));
    kill_diagnostic_->tick();
}

void SubLow::publish_depth(const maritime::State& state) {
    const double zero_before = depth_.zero();
    const double depth = depth_.correct(state, state_ && state_->killed && !state.killed);
    if (depth_.zero() > 0.0 && std::abs(depth_.zero() - zero_before) > NOTABLE_ZERO_CHANGE) {
        RCLCPP_WARN(get_logger(), "the board took its depth zero %.2f m under water: adding that", depth_.zero());
    }
    depth_publisher_.publish(depth + params_.depth_afloat, now());
    depth_diagnostic_->tick();
}

void SubLow::tend_tubes(const maritime::State& state) {
    if (!state.killed) {
        closed_for_kill_ = false;
        return;
    }
    if (!closed_for_kill_) {
        fail_moves("killed: the tubes and droppers are closed");
        const std::string closed(2, '\0');
        closed_for_kill_ =
            write(maritime::frame(maritime::TORPEDO, closed)) && write(maritime::frame(maritime::DROPPER, closed));
        tubes_.closed(state.uptime_ms);
    }
    tubes_.killed(state.uptime_ms);
}

bool SubLow::board_is_silent() const {
    return reconnected_ || (heard_ && std::chrono::steady_clock::now() - *heard_ >= maritime::ESC_INIT);
}

void SubLow::thrusters_callback(const sub_control_interfaces::msg::ThrusterCommand& msg) {
    const rclcpp::Time stamp(msg.header.stamp);
    command_diagnostic_->tick(stamp);
    const double age = (now() - stamp).seconds();
    if (age > params_.command_timeout) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, "ignoring a thruster command %.2f s old", age);
        return;
    }
    if (all_zero(msg.command)) {
        kill_.commander_stopped();
    }
    if (!kill_.allows_thrust() || board_is_silent() || board_protocol_ != maritime::PROTOCOL) {
        write(STOP);
        return;
    }
    std::array<double, maritime::NUM_THRUSTERS> commands{};
    std::ranges::transform(msg.command, commands.begin(), maritime::sanitize);
    if (!std::ranges::all_of(msg.command, [](double c) { return std::isfinite(c); })) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000,
                              "thruster commands are not all finite: stopping those thrusters");
    }
    write(maritime::thruster_frame(commands));
}

void SubLow::actuate(std::uint8_t type, const char* name, int id, bool open, const Answer& answer) {
    if (id >= (type == maritime::TORPEDO ? TORPEDOES : DROPPERS)) {
        answer(false, std::format("no {} {}", name, id));
        return;
    }
    const bool fire = type == maritime::TORPEDO && open;
    if (fire && !tubes_.may_open(id)) {
        answer(false, "torpedo 0 is still loaded, and opening tube 1 would release both: fire 0 first");
        return;
    }
    const std::string payload = {static_cast<char>(id), static_cast<char>(open)};
    const std::string done = std::format("{} {} {}", name, id, open ? "opened" : "closed");
    if (move_servo(maritime::frame(type, payload), done, answer) && fire) {
        tubes_.opened(state_ ? state_->uptime_ms : 0);
    }
}

bool SubLow::move_servo(const std::string& frame, const std::string& done, const Answer& answer) {
    if (board_protocol_.value_or(maritime::PROTOCOL) != maritime::PROTOCOL || !write(frame)) {
        answer(false, "the board is not connected, or speaks another protocol");
        return false;
    }
    moves_.push_back({std::chrono::steady_clock::now() + SERVO_TIME, done, answer});
    return true;
}

void SubLow::answer_moved() {
    if (!connected()) {
        fail_moves("the link to the board dropped before the servo had moved");
    }
    for (; !moves_.empty() && moves_.front().done_at <= std::chrono::steady_clock::now(); moves_.pop_front()) {
        moves_.front().answer(true, moves_.front().done);
    }
}

void SubLow::fail_moves(const std::string& reason) {
    for (const Move& move : std::exchange(moves_, {})) {
        move.answer(false, reason);
    }
}

void SubLow::diagnose_board(diagnostic_updater::DiagnosticStatusWrapper& status) {
    const auto known = [this](auto maritime::State::* field) {
        return state_ ? std::to_string((*state_).*field) : "unknown";
    };
    status.add("protocol", board_protocol_ ? std::to_string(*board_protocol_) : "unknown");
    status.add("last state", since(heard_));
    status.add("uptime [ms]", known(&maritime::State::uptime_ms));
    status.add("restarts seen", board_restarts_);
    status.add("watchdog stops", known(&maritime::State::stops));
    status.add("frames dropped by the board", known(&maritime::State::rx_errors));
    status.add("depth of the sensor [m]", state_ && state_->depth && depth_.depth()
                                              ? std::format("{:.3f}", *depth_.depth() + params_.depth_afloat)
                                              : "unknown");
    status.add("depth of the board's zero [m]", std::format("{:.3f}", depth_.zero() + params_.depth_afloat));
    status.add("torpedo 0", tubes_.loaded_0() ? "loaded, as far as sub_low knows" : "fired, or not known");

    const bool silent =
        !heard_ || std::chrono::steady_clock::now() - *heard_ >= std::chrono::duration<double>(BOARD_TIMEOUT);
    if (!connected()) {
        status.summary(DiagnosticStatus::ERROR, "not connected");
    } else if (silent) {
        status.summary(DiagnosticStatus::ERROR, std::format("no state for {:g} s", BOARD_TIMEOUT));
    } else if (board_protocol_ != maritime::PROTOCOL) {
        status.summary(
            DiagnosticStatus::ERROR,
            std::format("the board speaks protocol {}, not {}: flash maritime, or the thrusters will not move",
                        *board_protocol_, maritime::PROTOCOL));
    } else if (kill_.missed()) {
        status.summary(DiagnosticStatus::ERROR,
                       std::format("killed, as the link was out for {:.1f} s: engage the kill switch and release it",
                                   kill_.missed()->count()));
    } else if (!kill_.killed() && !kill_.allows_thrust()) {
        status.summary(DiagnosticStatus::ERROR,
                       "no thrust: sub_control did not answer the last kill, and may not know of it: engage the kill "
                       "switch and release it");
    } else if (state_->esc_init && !state_->killed) {
        status.summary(DiagnosticStatus::WARN,
                       "no thrust: the kill switch opened for a moment, or the board reset, and the ESCs are starting");
    } else if (state_->esc_init) {
        status.summary(DiagnosticStatus::OK, "released: the ESCs are starting");
    } else {
        status.summary(DiagnosticStatus::OK, state_->killed ? "killed" : "released");
    }
}

}

RCLCPP_COMPONENTS_REGISTER_NODE(sub_serial_drivers::SubLow)
