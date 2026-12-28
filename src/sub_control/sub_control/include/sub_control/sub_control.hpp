#pragma once

#include "sub_control/controller.hpp"
#include "sub_control/hindrance.hpp"
#include "sub_control/odom_frame.hpp"
#include "sub_control/reference_generator.hpp"
#include "sub_control/run_marker.hpp"
#include "sub_control/state_estimate.hpp"
#include "sub_control/sub_control_parameters.hpp"
#include "sub_control/thrusters.hpp"

#include <diagnostic_updater/diagnostic_updater.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <robot_localization/srv/set_pose.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/range.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <sub_control_interfaces/msg/controller_status.hpp>
#include <sub_control_interfaces/msg/error.hpp>
#include <sub_control_interfaces/msg/motion_setpoint.hpp>
#include <sub_control_interfaces/msg/pose_reset.hpp>
#include <sub_control_interfaces/msg/thruster_command.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sub_control {

// https://sw.avbotz.com/thalassic/control/
class SubControl : public rclcpp::Node {
   public:
    explicit SubControl(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
    ~SubControl() override;

   private:
    enum class Phase {
        NO_RUN,       // since the start, or since a kill before the pose was zeroed
        TAKING_OVER,  // the run of a sub_control that crashed, once it may arm
        ZEROING,      // armed, while the EKF zeroes the pose for a new run
        RUNNING,
        REZEROING,  // while the EKF zeroes the pose during the run
        ENDED,
    };
    bool armed() const;
    bool in_run_frame() const;
    void enter(Phase phase);

    struct Acknowledged {
        std::uint64_t id{0};
        bool rejected{false};
        std::uint64_t last_rejected_id{0};
    };

    void take_over(const RunState& run);
    void subscribe();
    void advertise();
    void apply_parameters(const Params& params);
    void log_thruster_changes(const Thrusters& before) const;

    void odom_callback(const nav_msgs::msg::Odometry& msg, const rclcpp::MessageInfo& info);
    void imu_callback(const sensor_msgs::msg::Imu& msg);
    void dvl_callback(const geometry_msgs::msg::TwistWithCovarianceStamped& msg);
    void kill_callback(const std_msgs::msg::Bool& msg);
    void motion_setpoint_callback(const sub_control_interfaces::msg::MotionSetpoint& msg);
    void reset_pose_callback(std_srvs::srv::Trigger::Response& response);

    void run();
    bool try_arm();
    void mark_run();
    std::string lost_estimate() const;
    bool frame_is_settled(const rclcpp::Time& now);
    void fly(const rclcpp::Time& now, double dt);
    AxisFeedback choose_feedback();
    ReferenceLimits reference_limits(const Vector6d& pose) const;
    void look_for_hindrance(const rclcpp::Time& now, const Vector6d& pose);
    Vector6d wrench(const ControlReference& reference, const AxisFeedback& feedback, double pose_z, double dt);
    void stop_thrusters(const rclcpp::Time& now);
    void let_go();

    void request_pose_reset(const rclcpp::Time& now);
    bool pose_reset_over(const rclcpp::Time& now);
    void begin_run();
    void continue_in_new_frame();

    MotionCommand decode(const sub_control_interfaces::msg::MotionSetpoint& msg) const;
    void warn_of_depth_limit(const MotionCommand& command) const;
    void acknowledge(std::uint64_t id);
    void reject(std::uint64_t id);
    void drop_targets() { acknowledge(0); }

    // With the altitude for z while that is tracked.
    Vector6d tracked_pose() const;
    Eigen::Vector2d pull() const;

    void publish_thrusters(const rclcpp::Time& now);
    void publish_pose_reset(bool new_run);
    void publish_expected_velocity(const rclcpp::Time& now);
    void publish_reckoned_velocity(const rclcpp::Time& now);
    void publish_status(const rclcpp::Time& now);
    sub_control_interfaces::msg::Error error_message() const;
    sub_control_interfaces::msg::ControllerStatus status_message() const;
    void log_arming_blockers();
    void log_changes(const Measured& before, const Measured& after) const;
    void diagnose_arming(diagnostic_updater::DiagnosticStatusWrapper& status);
    void diagnose_sensors(diagnostic_updater::DiagnosticStatusWrapper& status);
    void diagnose_thrusters(diagnostic_updater::DiagnosticStatusWrapper& status);

    std::unique_ptr<ParamListener> param_listener_;
    Params params_;
    ReferenceLimits limits_;

    StateEstimate estimate_;
    ReferenceGenerator generator_;
    MotionController controller_;
    Thrusters thrusters_;
    Hindrance hindrance_;
    OdomFrame frame_;
    std::unique_ptr<RunMarker> marker_;

    Phase phase_{Phase::NO_RUN};
    bool killed_{true};
    bool kill_seen_{false};
    bool commanded_{false};
    Measured measured_;
    std::string failsafe_reason_;
    std::vector<std::string> arming_blockers_;
    Acknowledged acknowledged_;
    std::uint32_t pose_resets_{0};
    std::optional<rclcpp::Time> reset_requested_;
    std::optional<rclcpp::Time> reset_done_;
    std::optional<rclcpp::Time> last_cycle_;
    std::optional<Eigen::Quaterniond> imu_to_base_;
    rclcpp::Clock steady_clock_{RCL_STEADY_TIME};
    std::optional<rclcpp::Time> marked_;

    std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions_;
    rclcpp::Publisher<sub_control_interfaces::msg::ThrusterCommand>::SharedPtr thruster_pub_;
    rclcpp::Publisher<sub_control_interfaces::msg::Error>::SharedPtr error_pub_;
    rclcpp::Publisher<sub_control_interfaces::msg::ControllerStatus>::SharedPtr status_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr armed_pub_;
    rclcpp::Publisher<sub_control_interfaces::msg::PoseReset>::SharedPtr pose_reset_pub_;
    rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr expected_velocity_pub_;
    rclcpp::Publisher<geometry_msgs::msg::TwistWithCovarianceStamped>::SharedPtr reckoned_velocity_pub_;
    rclcpp::Client<robot_localization::srv::SetPose>::SharedPtr set_pose_client_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_pose_srv_;
    tf2_ros::Buffer tf_buffer_;
    std::unique_ptr<tf2_ros::StaticTransformListener> tf_listener_;
    rclcpp::TimerBase::SharedPtr control_timer_;
    std::unique_ptr<diagnostic_updater::Updater> diagnostics_;  // last, as it reads the others
};

}
