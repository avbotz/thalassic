#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <diagnostic_updater/diagnostic_updater.hpp>
#include <diagnostic_updater/publisher.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <sub_control_interfaces/msg/thruster_command.hpp>
#include <sub_driver_interfaces/srv/launch_torpedo.hpp>
#include <sub_driver_interfaces/srv/set_dropper.hpp>
#include <sub_driver_interfaces/srv/set_grabber.hpp>

#include "sub_serial_drivers/depth_publisher.hpp"
#include "sub_serial_drivers/depth_zero.hpp"
#include "sub_serial_drivers/kill_watch.hpp"
#include "sub_serial_drivers/maritime_protocol.hpp"
#include "sub_serial_drivers/serial_node.hpp"
#include "sub_serial_drivers/sub_low_parameters.hpp"
#include "sub_serial_drivers/torpedo_tubes.hpp"

namespace sub_serial_drivers {

class SubLow : public SerialNode {
   public:
    explicit SubLow(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
    ~SubLow() override;

   private:
    using Answer = std::function<void(bool success, const std::string& message)>;

    bool handle_record(std::string_view record) override;
    void on_connect() override;

    void handle_state(const maritime::State& state);
    void follow_board(const maritime::State& state);
    void log_errors(const maritime::State& last, const maritime::State& next) const;
    void publish_kill_switch();
    void publish_depth(const maritime::State& state);
    void tend_tubes(const maritime::State& state);

    void thrusters_callback(const sub_control_interfaces::msg::ThrusterCommand& msg);
    bool board_is_silent() const;
    void actuate(std::uint8_t type, const char* name, int id, bool open, const Answer& answer);
    // Answers `done` once the servo has had its time. False if the frame could not be sent.
    bool move_servo(const std::string& frame, const std::string& done, const Answer& answer);
    void answer_moved();
    void fail_moves(const std::string& reason);

    void remember() const;
    void recall();

    void diagnose_board(diagnostic_updater::DiagnosticStatusWrapper& status);

    const sub_low::Params params_;
    const std::filesystem::path memory_;  // in RAM; an orderly exit removes it

    std::optional<int> board_protocol_;
    std::optional<maritime::State> state_;
    std::optional<SteadyTime> heard_;
    bool reconnected_{false};
    int board_restarts_{0};

    KillWatch kill_;
    DepthZero depth_;
    DepthPublisher depth_publisher_;
    TorpedoTubes tubes_;
    bool closed_for_kill_{false};

    struct Move {
        SteadyTime done_at;
        std::string done;
        Answer answer;
    };
    std::deque<Move> moves_;

    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr kill_pub_;
    rclcpp::Subscription<sub_control_interfaces::msg::ThrusterCommand>::SharedPtr thruster_sub_;
    rclcpp::Service<sub_driver_interfaces::srv::LaunchTorpedo>::SharedPtr launch_torpedo_srv_;
    rclcpp::Service<sub_driver_interfaces::srv::SetDropper>::SharedPtr set_dropper_srv_;
    rclcpp::Service<sub_driver_interfaces::srv::SetGrabber>::SharedPtr set_grabber_srv_;
    rclcpp::TimerBase::SharedPtr answer_timer_;
    std::unique_ptr<diagnostic_updater::HeaderlessTopicDiagnostic> kill_diagnostic_;
    std::unique_ptr<diagnostic_updater::HeaderlessTopicDiagnostic> depth_diagnostic_;
    std::unique_ptr<diagnostic_updater::TopicDiagnostic> command_diagnostic_;
};

}
