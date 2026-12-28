#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "sub_control_interfaces/msg/controller_status.hpp"
#include "sub_control_interfaces/msg/pose_reset.hpp"
#include "sub_mission/checkpoint.hpp"
#include "sub_mission/mission.hpp"
#include "sub_mission/mission_clock.hpp"
#include "sub_mission/trees.hpp"
#include "sub_mission_interfaces/msg/mission_status.hpp"
#include "sub_vision_interfaces/msg/prop_array.hpp"

namespace sub_mission {

// After a crash, the process that launch starts next carries the run on from the checkpoint.
class MissionNode : public rclcpp::Node {
   public:
    static constexpr int MAX_TAKEOVERS = 3;

    explicit MissionNode(const std::filesystem::path& directory = std::filesystem::temp_directory_path());
    ~MissionNode() override;

    void shut_down();

   private:
    using ControllerStatus = sub_control_interfaces::msg::ControllerStatus;
    using MissionStatus = sub_mission_interfaces::msg::MissionStatus;
    using PoseReset = sub_control_interfaces::msg::PoseReset;
    using PropArray = sub_vision_interfaces::msg::PropArray;

    enum class Phase {
        WAITING,
        RUNNING,
        LETTING_GO,
    };

    void subscribe();
    void on_kill_switch(bool killed);
    void on_setpoint_from_elsewhere(const Vehicle::SetpointMsg& msg);
    void on_control_status(const ControllerStatus& msg);
    void on_pose_reset(const PoseReset& msg);
    void on_release(std::int64_t stamp);
    void on_props(const PropArray& msg, const PropSet::Publisher& publisher);
    rcl_interfaces::msg::SetParametersResult on_parameters(const std::vector<rclcpp::Parameter>& changes);

    void take_over_checkpoint();
    void announce();

    void tick();
    void begin();
    void carry_on();
    void end(std::uint8_t state);
    void abandon();
    // Otherwise a sub_control that comes back from a crash would take hold of the vehicle.
    void insist_on_letting_go();
    void pause(const std::string& waiting);
    void resume();

    std::string missing_to_control() const;
    std::string missing_to_begin() const;
    bool is_reset_to_come() const { return resets_announced_ > resets_heard_; }

    void report_and_save();
    void publish_status(std::uint8_t state);
    std::vector<std::string> warnings() const;
    void save();

    const std::filesystem::path checkpoint_file_;
    Checkpoint checkpoint_;
    Mission mission_;
    std::optional<MissionTree> tree_;
    Phase phase_ = Phase::WAITING;
    std::string paused_for_;
    MissionClock::time_point process_began_;
    MissionClock::time_point let_go_since_;

    std::optional<std::int64_t> pending_release_;
    bool killed_ = true;
    // From one message: only together they tell whether this is still the same run.
    bool armed_ = false;
    bool failsafe_ = false;
    std::uint32_t resets_announced_ = 0;
    std::uint32_t resets_heard_ = 0;
    rclcpp::Time zeroed_{0, 0, RCL_ROS_TIME};
    std::optional<MissionClock::time_point> rebased_;
    bool has_moved_vehicle_ = false;
    bool let_go_by_others_ = false;

    std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions_;
    rclcpp::Publisher<MissionStatus>::SharedPtr status_publisher_;
    OnSetParametersCallbackHandle::SharedPtr on_parameters_;
    rclcpp::TimerBase::SharedPtr tick_timer_;
    rclcpp::TimerBase::SharedPtr status_timer_;
};

}
