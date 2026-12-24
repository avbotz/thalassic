#include "sub_serial_drivers/sub_low.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <format>
#include <fstream>
#include <system_error>
#include <vector>

#include <unistd.h>

#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <diagnostic_updater/update_functions.hpp>
#include <rclcpp_components/register_node_macro.hpp>

using namespace std::chrono_literals;

namespace sub_serial_drivers {

namespace maritime {

namespace {

constexpr size_t STATE_SIZE = 18;
constexpr std::uint8_t STATE_KILLED = 1 << 0;
constexpr std::uint8_t STATE_DEPTH_VALID = 1 << 1;
constexpr std::uint8_t STATE_ESC_INIT = 1 << 2;

void put_u32(std::string& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        out += static_cast<char>(value >> (8 * i));
    }
}

std::uint32_t get_u32(std::string_view in) {
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
        value |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(in[i])) << (8 * i);
    }
    return value;
}

}  // namespace

std::string cobs_encode(std::string_view data) {
    // Blocks of up to 254 nonzero bytes, each after a code byte of length + 1; a zero follows each not coded 0xFF.
    std::string out(1, '\0');
    size_t code_at = 0;
    const auto finish = [&]() {
        out[code_at] = static_cast<char>(out.size() - code_at);
        code_at = out.size();
        out += '\0';
    };
    for (const char byte : data) {
        if (out.size() - code_at == 0xFF) {
            finish();
        }
        if (byte == '\0') {
            finish();
        } else {
            out += byte;
        }
    }
    out[code_at] = static_cast<char>(out.size() - code_at);
    return out;
}

std::optional<std::string> cobs_decode(std::string_view encoded) {
    std::string out;
    for (size_t i = 0; i < encoded.size();) {
        const size_t code = static_cast<std::uint8_t>(encoded[i]);
        if (code == 0 || i + code > encoded.size()) {
            return std::nullopt;
        }
        const std::string_view block = encoded.substr(i + 1, code - 1);
        if (block.find('\0') != std::string_view::npos) {
            return std::nullopt;
        }
        out += block;
        i += code;
        if (code != 0xFF && i < encoded.size()) {
            out += '\0';
        }
    }
    return out;
}

std::string frame(std::uint8_t type, std::string_view payload) {
    std::string body(1, static_cast<char>(type));
    body += payload;
    // The leading delimiter ends whatever came before: a frame cut off when the port closed.
    return '\0' + cobs_encode(body) + '\0';
}

std::optional<State> parse_state(std::string_view record) {
    const auto body = cobs_decode(record);
    // The type, then at least the protocol.
    if (!body || body->size() < 2 || static_cast<std::uint8_t>((*body)[0]) != STATE) {
        return std::nullopt;
    }
    const std::string_view payload = std::string_view(*body).substr(1);
    State state{};
    state.protocol = static_cast<std::uint8_t>(payload[0]);
    if (state.protocol != PROTOCOL) {
        return state;
    }
    if (payload.size() != STATE_SIZE) {
        return std::nullopt;
    }
    const auto flags = static_cast<std::uint8_t>(payload[1]);
    const auto depth = std::bit_cast<float>(get_u32(payload.substr(2)));
    state.killed = (flags & STATE_KILLED) != 0;
    state.esc_init = (flags & STATE_ESC_INIT) != 0;
    // A reading, and a number.
    if ((flags & STATE_DEPTH_VALID) != 0 && std::isfinite(depth)) {
        state.depth = depth;
    }
    state.uptime_ms = get_u32(payload.substr(6));
    state.stops = get_u32(payload.substr(10));
    state.rx_errors = get_u32(payload.substr(14));
    return state;
}

double sanitize(double command) {
    return std::isfinite(command) ? std::clamp(command, -MAX_COMMAND, MAX_COMMAND) : 0.0;
}

std::string thruster_frame(const std::array<double, NUM_THRUSTERS>& commands) {
    std::string payload;
    for (const double command : commands) {
        put_u32(payload, std::bit_cast<std::uint32_t>(static_cast<float>(command)));
    }
    return frame(THRUSTERS, payload);
}

std::string grabber_frame(bool open) {
    std::string payload;
    // How closed it is.
    put_u32(payload, std::bit_cast<std::uint32_t>(open ? 0.0f : 1.0f));
    return frame(GRABBER, payload);
}

}  // namespace maritime

namespace {

using sub_driver_interfaces::srv::LaunchTorpedo;
using sub_driver_interfaces::srv::SetDropper;
using sub_driver_interfaces::srv::SetGrabber;

constexpr int NUM_TORPEDOES = 2;
constexpr int NUM_DROPPERS = 2;
const std::string STOP = maritime::thruster_frame({});
// For a servo to reach its new position, and what it holds to leave.
constexpr auto SERVO_TIME = 1s;
// Nobody reloads a tube faster than this: a shorter kill leaves the tubes as they were [ms, by the board's clock].
constexpr std::uint32_t RELOAD_MS = 10000;
// Older firmware's zero is less than this much older than the first state to report the release [ms]: that state waits
// for the next period, and the board's loop takes a few ms.
constexpr std::uint32_t OLD_ZERO_MS =
    maritime::OLD_ESC_INIT_MS + static_cast<std::uint32_t>(1e3 / maritime::STATE_RATE) + 10;
// Between two readings this close, a jump of SURFACE_BAND is not motion [ms, by the board's clock]. It is the board's
// zero moving if the next reading is within NEW_ZERO of it [m].
constexpr std::uint32_t CONSECUTIVE_MS = 300;
constexpr double NEW_ZERO = 0.1;
// Where the vehicle was longer ago than this says nothing about where it is [ms]: without the board there is no thrust,
// and from 1 m deep the hull floats up in about 5 s.
constexpr std::uint32_t DEPTH_LIFETIME_MS = 5000;
// An attitude older than this is not the vehicle's any more [s].
constexpr double ATTITUDE_LIFETIME = 0.5;
// Every kill looks like contact bounce for a quarter of a second. After this many states it was that.
constexpr int NEUTRAL_STATES = 5;
// A hand takes about this long to engage the switch and release it again, and older firmware then to report it [ms].
constexpr std::uint32_t OLD_KILL_AND_RELEASE_MS = 1250 + maritime::OLD_ESC_INIT_MS;

// One per device and user, in RAM.
std::filesystem::path memory(std::string device) {
    std::ranges::replace(device, '/', '.');
    return std::format("/dev/shm/sub_low{}.{}", device, getuid());
}

// Answers the request `header` came with, whenever it is called.
template <class Service>
auto respond_to(const std::shared_ptr<rclcpp::Service<Service>>& service,
                const std::shared_ptr<rmw_request_id_t>& header) {
    return [service, header](bool success, const std::string& message) {
        typename Service::Response response;
        response.success = success;
        response.message = message;
        service->send_response(*header, response);
    };
}

}  // namespace

SubLow::SubLow(const rclcpp::NodeOptions& options)
    : SerialNode("sub_low", options, '\0'),
      // Read-only, so the listener is not needed after this.
      params_(sub_low::ParamListener(get_node_parameters_interface(), get_logger()).get_params()),
      memory_(memory(get_parameter("device").as_string())) {
    recall();
    kill_pub_ = create_publisher<std_msgs::msg::Bool>("kill_switch", rclcpp::QoS(1).transient_local());
    depth_pub_ = create_publisher<nav_msgs::msg::Odometry>("odometry/depth", rclcpp::SensorDataQoS());
    thruster_sub_ = create_subscription<sub_control_interfaces::msg::ThrusterCommand>(
        "control/thrusters", rclcpp::QoS(1).best_effort(),
        [this](const sub_control_interfaces::msg::ThrusterCommand& msg) { thrusters_callback(msg); });
    odometry_sub_ =
        create_subscription<nav_msgs::msg::Odometry>("odometry/filtered", rclcpp::QoS(1).best_effort(),
                                                     [this](const nav_msgs::msg::Odometry& msg) { odometry_ = msg; });
    using Header = std::shared_ptr<rmw_request_id_t>;
    launch_torpedo_srv_ = create_service<LaunchTorpedo>(
        "launch_torpedo", [this](const std::shared_ptr<rclcpp::Service<LaunchTorpedo>> service, const Header header,
                                 const LaunchTorpedo::Request::SharedPtr request) {
            actuate(maritime::TORPEDO, "torpedo", request->torpedo_id, request->open, respond_to(service, header));
        });
    set_dropper_srv_ = create_service<SetDropper>(
        "set_dropper", [this](const std::shared_ptr<rclcpp::Service<SetDropper>> service, const Header header,
                              const SetDropper::Request::SharedPtr request) {
            actuate(maritime::DROPPER, "dropper", request->dropper_id, request->open, respond_to(service, header));
        });
    set_grabber_srv_ = create_service<SetGrabber>(
        "set_grabber", [this](const std::shared_ptr<rclcpp::Service<SetGrabber>> service, const Header header,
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
    // Fewer than one per watchdog period, and the board has been stopping the thrusters between them. Stamps from up to
    // 1 s ahead (the library's default) to command_timeout behind.
    command_diagnostic_ = std::make_unique<diagnostic_updater::TopicDiagnostic>(
        "control/thrusters", *diagnostics_, min_rate(1.0 / maritime::COMMAND_WATCHDOG),
        diagnostic_updater::TimeStampStatusParam(-1.0, params_.command_timeout), get_clock());
}

SubLow::~SubLow() {
    // Rather than leave the thrusters on their last command until the board's watchdog notices.
    write(STOP);
    std::error_code error;
    std::filesystem::remove(memory_, error);
}

void SubLow::on_connect() {
    // Stop the thrusters without waiting for the watchdog. The leading delimiter ends any frame the board was cut in.
    write(STOP);
    reconnected_ = true;
    answer_failed("the link to the board dropped before the servo had moved");
}

bool SubLow::handle_record(std::string_view record) {
    const auto state = maritime::parse_state(record);
    if (!state) {
        return false;
    }
    handle_state(*state);
    last_state_ = std::chrono::steady_clock::now();
    reconnected_ = false;
    if (state_) {
        remember();
    }
    return true;
}

void SubLow::remember() const {
    // Renamed into place once it is all there: a crash leaves the last one, and so does a full /dev/shm.
    const std::filesystem::path next = memory_.string() + ".new";
    std::ofstream file(next);
    file << last_state_->time_since_epoch().count() << ' ' << state_->uptime_ms << ' ' << state_->killed << ' '
         << state_->esc_init << ' ' << state_->stops << ' ' << state_->rx_errors << ' ' << old_firmware_ << ' '
         << kill_answered_ << ' ' << (missed_ ? missed_->count() : 0.0) << ' ' << zero_depth_ << '\n';
    if (file.flush()) {
        std::error_code error;
        std::filesystem::rename(next, memory_, error);
    }
}

void SubLow::recall() {
    std::ifstream file(memory_);
    SteadyTime::rep heard = 0;
    maritime::State state{};
    state.protocol = maritime::PROTOCOL;
    bool old_firmware = false;
    bool kill_answered = false;
    double missed = 0.0;
    file >> heard >> state.uptime_ms >> state.killed >> state.esc_init >> state.stops >> state.rx_errors >>
        old_firmware >> kill_answered >> missed >> zero_depth_;
    if (!file) {
        return;
    }
    last_state_ = SteadyTime(SteadyTime::duration(heard));
    state_ = state;
    old_firmware_ = old_firmware;
    kill_answered_ = kill_answered;
    if (missed > 0.0) {
        missed_ = std::chrono::duration<double>(missed);
    }
    killed_ = state.killed || missed_;
    RCLCPP_WARN(get_logger(), "started in place of one that crashed, which last heard the board %s",
                since(last_state_).c_str());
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
    const SteadyTime now = std::chrono::steady_clock::now();
    if (state_) {
        // A reset drops the link too. The uptime alone would miss one out of touch for longer than the board had been
        // up.
        const std::chrono::milliseconds uptime(state.uptime_ms);
        const std::chrono::milliseconds uptime_before(state_->uptime_ms);
        const auto expected = uptime_before + (now - *last_state_) - 1s;
        const bool restarted = uptime < uptime_before || (reconnected_ && uptime < expected);
        if (restarted) {
            ++board_restarts_;
            RCLCPP_ERROR(get_logger(), "the board restarted (uptime %u ms, was %u ms)", state.uptime_ms,
                         state_->uptime_ms);
            zero_unsure_ = true;
            if (now - *last_state_ > std::chrono::milliseconds(DEPTH_LIFETIME_MS)) {
                depths_.clear();
            }
        }
        // By the board's clock, as its states may have waited here. A restart does not end a kill, so a kill and its
        // release would both have come before it or both after it.
        const std::chrono::nanoseconds silence =
            restarted ? std::max<std::chrono::nanoseconds>(now - *last_state_ - uptime, uptime)
                      : uptime - uptime_before;
        if (silence >= kill_and_release() && !state.killed) {
            missed_ = silence;
            RCLCPP_ERROR(
                get_logger(),
                "nothing from the board for %.1f s, in which the kill switch may have been engaged and released: "
                "killed until that is done again",
                missed_->count());
        }
        if (state.stops > state_->stops) {
            RCLCPP_ERROR(get_logger(), "no thruster commands reached the board for %g s: it stopped the thrusters",
                         maritime::COMMAND_WATCHDOG);
        }
        if (state.rx_errors > state_->rx_errors) {
            RCLCPP_ERROR(get_logger(), "the board dropped %u frames from sub_low", state.rx_errors - state_->rx_errors);
        }
    }
    neutral_states_ = state.esc_init && !state.killed ? neutral_states_ + 1 : 0;
    if (neutral_states_ == NEUTRAL_STATES) {
        RCLCPP_ERROR(get_logger(),
                     "the kill switch opened for a moment, or the board reset: no thrust until the ESCs have started");
    }

    // The ESCs get power at the release, which older firmware reports late.
    if (state.killed && !state.esc_init) {
        escs_powered_.reset();
    } else if (state_ && state_->killed && !state_->esc_init) {
        escs_powered_ = state.esc_init ? now : now - std::chrono::milliseconds(maritime::OLD_ESC_INIT_MS);
        if (!state.esc_init && !missed_ && !old_firmware_) {
            old_firmware_ = true;
            RCLCPP_WARN(get_logger(),
                        "the board has older firmware, with which a bounce of the kill switch ends the run: flash "
                        "maritime");
        }
    }
    if (state.esc_init) {
        old_firmware_ = false;
    }
    if (state.killed) {
        missed_.reset();
    }
    const bool escs_starting =
        escs_powered_ && now - *escs_powered_ < std::chrono::duration<double>(params_.esc_startup);
    // Before kill_switch, as what follows that should go by a depth with the zero put right.
    if (state.depth) {
        publish_depth(corrected_depth(state));
        depth_diagnostic_->tick();
    }
    const bool was_killed = std::exchange(killed_, state.killed || escs_starting || missed_);
    if (killed_ && !was_killed) {
        kill_answered_ = false;
    }
    std_msgs::msg::Bool msg;
    msg.data = killed_;
    kill_pub_->publish(msg);
    kill_diagnostic_->tick();
    tend_tubes(state);
    state_ = state;
}

std::chrono::milliseconds SubLow::kill_and_release() const {
    return std::chrono::milliseconds(old_firmware_ ? OLD_KILL_AND_RELEASE_MS : maritime::ESC_INIT_MS);
}

double SubLow::corrected_depth(const maritime::State& state) {
    const double raw = *state.depth;
    const bool restarted = std::exchange(zero_unsure_, false);
    while (!restarted && !depths_.empty() &&
           (state.uptime_ms - depths_.front().first > DEPTH_LIFETIME_MS ||
            (depths_.size() > 3 && depths_[3].first + OLD_ZERO_MS <= state.uptime_ms))) {
        depths_.pop_front();
    }
    const std::optional<double> before = depth_at(UINT32_MAX);
    const double kept = raw + zero_depth_;  // if the board's zero has not moved
    const bool released = state_ && state_->killed && !state.killed;
    if (restarted) {
        // A board that carries on has kept its zero. Any other took one where it came up, unless having kept it makes
        // for the smaller move: newer firmware may, and have been killed since.
        const bool carries_on = state.esc_init && !state.killed;
        if (!carries_on && (!before || std::abs(raw) < std::abs(kept - *before))) {
            board_zeroed(before.value_or(0.0));
        }
        // Timed by the clock from before the restart.
        depths_.clear();
    } else if (released && !state_->esc_init) {
        // Older firmware takes one at every release: that long ago, when it was 0 deep.
        board_zeroed(depth_at(state.uptime_ms - OLD_ZERO_MS).value_or(0.0));
    } else if (released && zero_depth_ > 0.0 && before) {
        // Newer firmware may have moved one it took under water: that shows in the state that reports the release.
        board_zeroed(*before - raw);
    } else if (state.killed && before && std::abs(kept - *before) > maritime::SURFACE_BAND &&
               state.uptime_ms - depths_.back().first < CONSECUTIVE_MS &&
               (std::abs(raw) < NEW_ZERO || std::abs(raw - *before) < maritime::SURFACE_BAND)) {
        // Older firmware's, as it takes it. Or back, after a wild reading that looked like that.
        board_zeroed(*before - raw);
    }
    depths_.emplace_back(state.uptime_ms, raw + zero_depth_);
    return depths_.back().second;
}

std::optional<double> SubLow::depth_at(std::uint32_t uptime_ms) const {
    if (depths_.empty()) {
        return std::nullopt;
    }
    std::vector<double> last;
    for (auto it = depths_.rbegin(); it != depths_.rend() && last.size() < 3; ++it) {
        if (it->first <= uptime_ms) {
            last.push_back(it->second);
        }
    }
    std::ranges::sort(last);
    return last.empty() ? depths_.front().second : last[last.size() / 2];
}

void SubLow::board_zeroed(double depth) {
    const double before = std::exchange(zero_depth_, depth > maritime::SURFACE_BAND ? depth : 0.0);
    // Not again for the same zero.
    if (zero_depth_ > 0.0 && std::abs(zero_depth_ - before) > 0.05) {
        RCLCPP_WARN(get_logger(), "the board took its depth zero %.2f m under water: adding that", depth);
    }
}

void SubLow::publish_depth(double depth) {
    nav_msgs::msg::Odometry odom;
    odom.header.stamp = now();
    odom.header.frame_id = params_.depth_frame_id;
    odom.child_frame_id = params_.depth_child_frame_id;
    // The board reports depth (positive down) from where the sensor is afloat; ENU z is positive up, from the surface.
    odom.pose.pose.position.z = -(depth + params_.depth_afloat) - sensor_height();
    odom.pose.pose.orientation.w = 1.0;
    odom.pose.covariance[14] = params_.depth_z_variance;
    depth_pub_->publish(odom);
}

double SubLow::sensor_height() const {
    const std::vector<double>& position = params_.depth_sensor_position;
    if (odometry_ && std::abs((now() - rclcpp::Time(odometry_->header.stamp)).seconds()) < ATTITUDE_LIFETIME) {
        const auto& q = odometry_->pose.pose.orientation;
        // z of the position turned by the attitude.
        const double height = 2.0 * (q.x * q.z - q.w * q.y) * position[0] +
                              2.0 * (q.y * q.z + q.w * q.x) * position[1] +
                              (1.0 - 2.0 * (q.x * q.x + q.y * q.y)) * position[2];
        if (std::isfinite(height)) {
            return height;
        }
    }
    return position[2];
}

void SubLow::thrusters_callback(const sub_control_interfaces::msg::ThrusterCommand& msg) {
    const rclcpp::Time now = this->now();
    const rclcpp::Time stamp(msg.header.stamp, now.get_clock_type());
    command_diagnostic_->tick(stamp);
    const double age = (now - stamp).seconds();
    if (age > params_.command_timeout) {
        // Delayed in the graph: acting on it would replay the past. The watchdog stops the thrusters if none follows.
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, "ignoring a thruster command %.2f s old", age);
        return;
    }
    // Not later: one that has just woken up also stops, for want of a pose, before it goes on.
    if (killed_ && std::ranges::all_of(msg.command, [](double c) { return c == 0.0; })) {
        kill_answered_ = true;
    }
    // Once the port is open again, and after a silence, what the board says next decides whether there is thrust.
    const bool silent =
        reconnected_ || (last_state_ && std::chrono::steady_clock::now() - *last_state_ >= kill_and_release());
    if (killed_ || silent || !kill_answered_) {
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

void SubLow::tend_tubes(const maritime::State& state) {
    if (!state.killed) {
        tubes_closed_ = false;
        return;
    }
    if (!tubes_closed_) {
        answer_failed("killed: the tubes and droppers are closed");
        // Which one does not matter: each servo has one closed position.
        const std::string close(2, '\0');
        tubes_closed_ =
            write(maritime::frame(maritime::TORPEDO, close)) && write(maritime::frame(maritime::DROPPER, close));
        tubes_empty_ms_ = state.uptime_ms;
    }
    // A restart takes the board's clock back.
    tubes_empty_ms_ = std::min(tubes_empty_ms_, state.uptime_ms);
    if (state.uptime_ms - tubes_empty_ms_ >= RELOAD_MS) {
        torpedo_0_loaded_ = true;
    }
}

void SubLow::actuate(std::uint8_t type, const char* name, int id, bool open, const Answer& answer) {
    if (id < 0 || id >= (type == maritime::TORPEDO ? NUM_TORPEDOES : NUM_DROPPERS)) {
        answer(false, std::format("no {} {}", name, id));
        return;
    }
    const bool fire = type == maritime::TORPEDO && open;
    if (fire && id == 1 && torpedo_0_loaded_) {
        answer(false, "torpedo 0 is still loaded, and opening tube 1 would release both: fire 0 first");
        return;
    }
    const std::string payload = {static_cast<char>(id), static_cast<char>(open)};
    const std::string done = std::format("{} {} {}", name, id, open ? "opened" : "closed");
    if (move_servo(maritime::frame(type, payload), done, answer) && fire) {
        torpedo_0_loaded_ = false;
        tubes_empty_ms_ = state_ ? state_->uptime_ms : 0;
    }
}

bool SubLow::move_servo(const std::string& frame, const std::string& done, const Answer& answer) {
    if (!connected()) {
        answer(false, "the board is not connected");
        return false;
    }
    if (!write(frame)) {
        answer(false, "serial write failed");
        return false;
    }
    moves_.push_back({std::chrono::steady_clock::now() + SERVO_TIME, done, answer});
    return true;
}

void SubLow::answer_moved() {
    if (!connected()) {
        answer_failed("the link to the board dropped before the servo had moved");
    }
    for (; !moves_.empty() && moves_.front().done_at <= std::chrono::steady_clock::now(); moves_.pop_front()) {
        moves_.front().answer(true, moves_.front().done);
    }
}

void SubLow::answer_failed(const std::string& reason) {
    for (const Move& move : std::exchange(moves_, {})) {
        move.answer(false, reason);
    }
}

void SubLow::diagnose_board(diagnostic_updater::DiagnosticStatusWrapper& status) {
    const auto known = [this](auto maritime::State::* field) {
        return state_ ? std::to_string((*state_).*field) : "unknown";
    };
    status.add("protocol", board_protocol_ ? std::to_string(*board_protocol_) : "unknown");
    status.add("last state", since(last_state_));
    status.add("uptime [ms]", known(&maritime::State::uptime_ms));
    status.add("restarts seen", board_restarts_);
    status.add("watchdog stops", known(&maritime::State::stops));
    status.add("frames dropped by the board", known(&maritime::State::rx_errors));
    status.add("depth of the sensor [m]", state_ && state_->depth
                                              ? std::format("{:.3f}", depths_.back().second + params_.depth_afloat)
                                              : "unknown");
    status.add("depth of the board's zero [m]", std::format("{:.3f}", zero_depth_ + params_.depth_afloat));
    status.add("torpedo 0", torpedo_0_loaded_ ? "loaded, as far as sub_low knows" : "fired, or not known");
    // Whether the kill switch and depth keep coming is the topic statuses' to report.
    using diagnostic_msgs::msg::DiagnosticStatus;
    const bool state_recent = last_state_ && std::chrono::steady_clock::now() - *last_state_ <
                                                 std::chrono::duration<double>(maritime::STATE_TIMEOUT);
    if (!connected()) {
        status.summary(DiagnosticStatus::ERROR, "not connected");
    } else if (!state_recent) {
        status.summary(DiagnosticStatus::ERROR,
                       std::format("no state for {:g} s (firmware older than protocol {} sends text, not frames)",
                                   maritime::STATE_TIMEOUT, maritime::PROTOCOL));
    } else if (board_protocol_ != maritime::PROTOCOL) {
        status.summary(DiagnosticStatus::ERROR,
                       std::format("the board speaks protocol {}, not {}: the thrusters will not move",
                                   *board_protocol_, maritime::PROTOCOL));
    } else if (missed_) {
        status.summary(DiagnosticStatus::ERROR,
                       std::format("killed, as the link was out for {:.1f} s: engage the kill switch and release it",
                                   missed_->count()));
    } else if (!killed_ && !kill_answered_) {
        status.summary(DiagnosticStatus::ERROR,
                       "no thrust: sub_control did not answer the last kill, and may not know of it: engage the kill "
                       "switch and release it");
    } else if (neutral_states_ >= NEUTRAL_STATES) {
        status.summary(DiagnosticStatus::WARN,
                       "no thrust: the kill switch opened for a moment, or the board reset, and the ESCs are starting");
    } else if (old_firmware_) {
        status.summary(DiagnosticStatus::WARN,
                       "older firmware: a bounce of the kill switch ends the run. Flash maritime");
    } else if (state_->esc_init || killed_ != state_->killed) {
        status.summary(DiagnosticStatus::OK, "released: the ESCs are starting");
    } else {
        status.summary(DiagnosticStatus::OK, state_->killed ? "killed" : "released");
    }
}

}  // namespace sub_serial_drivers

RCLCPP_COMPONENTS_REGISTER_NODE(sub_serial_drivers::SubLow)
