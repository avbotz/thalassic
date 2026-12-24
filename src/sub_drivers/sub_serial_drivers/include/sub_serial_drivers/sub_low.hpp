#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <diagnostic_updater/diagnostic_updater.hpp>
#include <diagnostic_updater/publisher.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <sub_control_interfaces/msg/thruster_command.hpp>
#include <sub_driver_interfaces/srv/launch_torpedo.hpp>
#include <sub_driver_interfaces/srv/set_dropper.hpp>
#include <sub_driver_interfaces/srv/set_grabber.hpp>

#include "sub_serial_drivers/serial_node.hpp"
#include "sub_serial_drivers/sub_low_parameters.hpp"

namespace sub_serial_drivers {

// Maritime board protocol 3 (board side: https://sw.avbotz.com/maritime/protocol/). Every frame on the wire is
//
//   0x00, COBS(type, payload), 0x00
//
// with multi-byte fields little-endian and floats IEEE 754 single precision. The parts sub_low uses:
//
//   host -> board
//     THRUSTERS   f32 command[8]
//     TORPEDO     u8 id, u8 open (0, 1)
//     DROPPER     u8 id, u8 open (0, 1)
//     GRABBER     f32 closed (0 open, 1 closed)
//   board -> host, at 10 Hz
//     STATE       u8 protocol, u8 flags, f32 depth_m, u32 uptime_ms,
//                 u32 command_timeouts, u32 rx_errors
namespace maritime {

// PROTOCOL_VERSION in the firmware. Older firmware speaks text, so sends no frames at all.
constexpr int PROTOCOL = 3;
constexpr int NUM_THRUSTERS = 8;
// All a Basic ESC has: the board sends it 1500 +/- 400 * command us. What limits the thrusters is the current all eight
// draw together, which sub_control budgets and the firmware caps.
constexpr double MAX_COMMAND = 1.0;
// The board stops every thruster after this long without a command [s] (COMMAND_TIMEOUT_MS in the firmware).
constexpr double COMMAND_WATCHDOG = 0.5;
// [Hz] (STATE_PERIOD_MS in the firmware).
constexpr double STATE_RATE = 10.0;
// Ten missed states [s].
constexpr double STATE_TIMEOUT = 10.0 / STATE_RATE;
// The board says killed, with ESC_INIT, for this long after a release [ms] (ESC_INIT_MS in the firmware).
constexpr std::uint32_t ESC_INIT_MS = 3000;
// Firmware that never flags ESC_INIT obeys commands, and reports the release, this long after it [ms]: before the ESCs
// have armed.
constexpr std::uint32_t OLD_ESC_INIT_MS = 750;
// A depth zero the board took deeper than this is not the surface [m]. Afloat the sensor is ~0.12 m under, and a zero
// taken in air, on a wave or with the vehicle held just under is still one. As in the firmware.
constexpr double SURFACE_BAND = 0.3;

// Frame types (include/protocol.h in the firmware).
constexpr std::uint8_t THRUSTERS = 0x01;
constexpr std::uint8_t TORPEDO = 0x02;
constexpr std::uint8_t DROPPER = 0x03;
constexpr std::uint8_t GRABBER = 0x04;
constexpr std::uint8_t STATE = 0x81;

struct State {
    int protocol;
    bool killed;
    // The thrusters are held at neutral while the ESCs start. With `killed`, since the release; without it, because the
    // kill switch opened (for a moment, or it is the start of a kill) or the board reset itself.
    bool esc_init;
    // [m, positive down], from the board's zero; nothing while the board cannot read its pressure sensor.
    std::optional<double> depth;
    std::uint32_t uptime_ms;
    // Times the board's watchdog stopped the thrusters because commands stopped.
    std::uint32_t stops;
    // Host frames the board dropped.
    std::uint32_t rx_errors;
    bool operator==(const State&) const = default;
};

// `data` with its zero bytes encoded away, so a zero can end it.
std::string cobs_encode(std::string_view data);
// What cobs_encode() made `encoded` from, or nothing if it cannot have.
std::optional<std::string> cobs_decode(std::string_view encoded);
// The frame of `type`, delimiters and all.
std::string frame(std::uint8_t type, std::string_view payload);
// The STATE in `record` (between two delimiters), or nothing if it is another frame or garbled. Only `protocol` is set
// when it is not PROTOCOL: another protocol's layout is unknown.
std::optional<State> parse_state(std::string_view record);
// A thruster command the ESCs can take: NaN/inf stop, the rest within +/-MAX_COMMAND.
double sanitize(double command);
std::string thruster_frame(const std::array<double, NUM_THRUSTERS>& commands);
// Opens or closes the grabber all the way.
std::string grabber_frame(bool open);

}  // namespace maritime

// Bridge to the maritime board over USB serial: control/thrusters out, one THRUSTERS frame each; kill_switch and
// odometry/depth in; the launch_torpedo, set_dropper and set_grabber services.
//
// Thrusters are stopped whenever the port (re)opens and on exit, and a command older than `command_timeout` is not
// acted on. When commands stop, the board's own watchdog stops the thrusters. An ESC that is commanded before it has
// armed may never arm, so after a release kill_switch stays true until `esc_startup` has passed. While it is true every
// command is sent on as a stop. So is every one after it, if none of those was a stop by itself: a sub_control that
// stood still all through a kill does not know of it, and goes on with the run from before.
//
// A lost link does not fake a kill: the run goes on once the board has been heard again. But after a silence in which
// the switch can have been engaged and released, someone may be at the propellers, and they stay off: kill_switch is
// true until the switch has been engaged and released again. A driver that takes the place of one that crashed finds
// what that one heard last, so its absence counts as such a silence.
//
// Depth is from the surface, whatever the board counts from: `depth_afloat` is added, and so is how deep the board's
// zero is if it was taken under water. Older firmware takes one at every release, any firmware when it powers up. It is
// also base_link's, by the attitude in odometry/filtered: robot_localization does not know that the sensor is elsewhere
// on the vehicle (`depth_sensor_position`).
//
// The services answer once the servo has had time to move. A kill closes the tubes and droppers.
class SubLow : public SerialNode {
   public:
    explicit SubLow(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
    ~SubLow() override;

   private:
    // Sends a service's response.
    using Answer = std::function<void(bool success, const std::string& message)>;

    bool handle_record(std::string_view record) override;
    void on_connect() override;
    void handle_state(const maritime::State& state);
    // A shorter silence of the board hides no kill together with its release.
    std::chrono::milliseconds kill_and_release() const;
    // Leaves what this process knows of the switch and of the board's zero to the next one, should it crash, and takes
    // up what the last one left.
    void remember() const;
    void recall();
    // How deep `state` puts the sensor below where it is afloat.
    double corrected_depth(const maritime::State& state);
    // Where the sensor was at `uptime_ms` by the board's clock, if there has been a depth lately: the middle one of the
    // last three until then, as one of them may be wild, or else the first after it.
    std::optional<double> depth_at(std::uint32_t uptime_ms) const;
    // The board took a zero where the sensor was `depth` below where it is afloat.
    void board_zeroed(double depth);
    void publish_depth(double depth);
    // How far the sensor is above base_link [m]: as if level while there is no recent attitude.
    double sensor_height() const;
    void thrusters_callback(const sub_control_interfaces::msg::ThrusterCommand& msg);
    // Closes the tubes and droppers on a kill, and notes when a torpedo may have been loaded.
    void tend_tubes(const maritime::State& state);
    // Opens or closes torpedo or dropper `id` (`type` TORPEDO or DROPPER).
    void actuate(std::uint8_t type, const char* name, int id, bool open, const Answer& answer);
    // Sends a servo's `frame`, and answers `done` once the servo has had time to move. False if it could not be sent.
    bool move_servo(const std::string& frame, const std::string& done, const Answer& answer);
    void answer_moved();
    // Fails every move under way.
    void answer_failed(const std::string& reason);
    void diagnose_board(diagnostic_updater::DiagnosticStatusWrapper& status);

    const sub_low::Params params_;
    // For remember(). An orderly exit removes it, and so does a reboot, with which the clock starts anew.
    const std::filesystem::path memory_;

    // What the board last said.
    std::optional<int> board_protocol_;
    std::optional<maritime::State> state_;
    std::optional<SteadyTime> last_state_;
    bool reconnected_{false};  // since then
    int board_restarts_{0};

    // The release, if this process saw it.
    std::optional<SteadyTime> escs_powered_;
    // As last published: the board says so, or was silent for too long, or the ESCs are still starting. No thrust
    // meanwhile.
    bool killed_{false};
    // sub_control knows of the last kill: control/thrusters said stop while it lasted, as it does at once.
    bool kill_answered_{true};
    // For how long it was silent, if a kill and its release may have passed in that. Until the next kill.
    std::optional<std::chrono::duration<double>> missed_;
    // The board has reported a release without ESC_INIT.
    bool old_firmware_{false};
    // For how many states in a row the board has held the thrusters at neutral without a kill.
    int neutral_states_{0};

    // How deep the board's zero is below where the sensor is afloat [m].
    double zero_depth_{0.0};
    // It may have moved: the board restarted, and there has been no depth since.
    bool zero_unsure_{false};
    // Corrected depths with the board's uptime [ms], back to the last three before older firmware took its zero, if it
    // reported a release now.
    std::deque<std::pair<std::uint32_t, double>> depths_;
    std::optional<nav_msgs::msg::Odometry> odometry_;

    // On this kill.
    bool tubes_closed_{false};
    // The one shooter servo passes tube 0 on its way to tube 1: opening 1 with torpedo 0 in its tube releases both.
    bool torpedo_0_loaded_{false};
    // Since when someone could have been loading it while killed [ms, by the board's uptime].
    std::uint32_t tubes_empty_ms_{0};

    struct Move {
        SteadyTime done_at;
        std::string done;
        Answer answer;
    };
    std::deque<Move> moves_;

    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr kill_pub_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr depth_pub_;
    rclcpp::Subscription<sub_control_interfaces::msg::ThrusterCommand>::SharedPtr thruster_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odometry_sub_;
    rclcpp::Service<sub_driver_interfaces::srv::LaunchTorpedo>::SharedPtr launch_torpedo_srv_;
    rclcpp::Service<sub_driver_interfaces::srv::SetDropper>::SharedPtr set_dropper_srv_;
    rclcpp::Service<sub_driver_interfaces::srv::SetGrabber>::SharedPtr set_grabber_srv_;
    rclcpp::TimerBase::SharedPtr answer_timer_;
    std::unique_ptr<diagnostic_updater::HeaderlessTopicDiagnostic> kill_diagnostic_;
    std::unique_ptr<diagnostic_updater::HeaderlessTopicDiagnostic> depth_diagnostic_;
    std::unique_ptr<diagnostic_updater::TopicDiagnostic> command_diagnostic_;
};

}  // namespace sub_serial_drivers
