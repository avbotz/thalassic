#ifndef SUB_CONTROL_SUB_CONTROL_HPP_
#define SUB_CONTROL_SUB_CONTROL_HPP_

#include "sub_control/allocator.hpp"
#include "sub_control/controller.hpp"
#include "sub_control/reference_generator.hpp"
#include "sub_control/safety.hpp"
// Generated from src/sub_control_parameters.yaml.
#include "sub_control/sub_control_parameters.hpp"
#include "sub_control/utils.hpp"
#include "sub_control_interfaces/msg/controller_status.hpp"
#include "sub_control_interfaces/msg/error.hpp"
#include "sub_control_interfaces/msg/motion_setpoint.hpp"
#include "sub_control_interfaces/msg/thruster_command.hpp"

#include <diagnostic_updater/diagnostic_updater.hpp>

#include <Eigen/Dense>
#include <nav_msgs/msg/odometry.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <robot_localization/srv/set_pose.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/range.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/header.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// Trajectory generator -> control law -> thrust allocation, plus arming and watchdogs.
// See https://sw.avbotz.com/thalassic/control/.
class SubControl : public rclcpp::Node {
   public:
    SubControl();

   private:
    void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg);
    void imu_callback(const sensor_msgs::msg::Imu::SharedPtr msg);
    void altitude_callback(const sensor_msgs::msg::Range::SharedPtr msg);
    void kill_callback(const std_msgs::msg::Bool::SharedPtr msg);

    void motion_setpoint_callback(const sub_control_interfaces::msg::MotionSetpoint::SharedPtr msg);

    void run();
    // Arms once released after a kill with nothing blocking it; returns whether armed.
    bool try_arm(const rclcpp::Time& now);
    void set_armed(bool armed);

    // Queued while the pose reset is under way. `id` is acknowledged in control/error and control/status.
    void apply_command(const MotionCommand& command, const std::string& source, std::uint64_t id);
    void acknowledge(std::uint64_t id, const std::string& rejected);
    void apply_pending_commands();
    // Asks the EKF to zero x, y and yaw. Stamped with run()'s cycle time so seconds_since() never sees it ahead.
    void request_pose_reset(const rclcpp::Time& now);
    void seed();
    void reset_pose_callback(const std::shared_ptr<std_srvs::srv::Trigger::Response>& response);
    void rebase(bool zeroed);
    void update_health();
    void publish_thrusters(const rclcpp::Time& now, const ThrusterArray& command);
    void publish_zero_thrusters(const rclcpp::Time& now);
    void publish_diagnostics(const rclcpp::Time& now, const ThrusterOutput& output, const Vector6d& wrench);
    void diagnose_arming(diagnostic_updater::DiagnosticStatusWrapper& status);
    void diagnose_sensors(diagnostic_updater::DiagnosticStatusWrapper& status);
    void diagnose_thrusters(diagnostic_updater::DiagnosticStatusWrapper& status);

    // [x, y, z, roll, pitch, yaw], z in odom (depth) coordinates even while the z target is an altitude.
    Vector6d measured_pose() const;
    // measured_pose() with z the altitude while z tracks it.
    Vector6d tracked_pose() const;
    // Since an event this node timed itself (infinite if none, or if the clock went back).
    double seconds_since(const std::optional<rclcpp::Time>& stamp, const rclcpp::Time& now) const;
    // By message stamp (see message_age()).
    double age(const std::optional<rclcpp::Time>& stamp, const rclcpp::Time& now) const;
    // The time a message describes: its stamp, or its arrival if it has none.
    rclcpp::Time stamp_of(const std_msgs::msg::Header& header) const;
    // The DVL altitude, or NaN if it is older than safety.altitude.depth_hold_after.
    double fresh_altitude(const rclcpp::Time& now) const;
    bool altitude_fresh(const rclcpp::Time& now) const;
    bool odometry_fresh(const rclcpp::Time& now) const;
    // Whether the EKF is measuring x/y velocity and z, by its covariance.
    bool dvl_measured() const;
    bool depth_measured() const;
    // Empty while the pose reset is under way, then whether the EKF confirmed it (false: timed out, warns).
    std::optional<bool> pose_reset_result(const rclcpp::Time& now);
    ArmingInputs arming_inputs(const rclcpp::Time& now) const;
    ArmingLimits arming_limits() const;

    void apply_parameters(const sub_control::Params& params);
    // Rejects a change failing a cross-parameter check, before the parameter listener takes it up.
    rcl_interfaces::msg::SetParametersResult check_parameters(const std::vector<rclcpp::Parameter>& changes) const;

    // Parameters, as set and mapped onto the pipeline
    std::unique_ptr<sub_control::ParamListener> param_listener_;
    sub_control::Params params_;
    ControlGains gains_;
    VehicleModel model_;
    ReferenceLimits limits_;
    ThrusterSettings thruster_settings_;

    // Pipeline
    ReferenceGenerator generator_;
    MotionController controller_;
    ThrusterAllocator allocator_;
    AxisFlags controllable_{true, true, true, true, true, true};
    ThrusterArray last_command_{};
    Vector6d last_wrench_{Vector6d::Zero()};
    ThrusterOutput last_output_;

    // Latest measurements, timed by their stamps
    VehicleState state_;
    std::optional<rclcpp::Time> odom_time_;
    std::optional<rclcpp::Time> imu_time_;       // any IMU message: attitude is measured
    std::optional<rclcpp::Time> imu_rate_time_;  // the gyro rate in state_ came from the IMU
    double altitude_{NAN};
    std::optional<rclcpp::Time> altitude_time_;
    // odometry/filtered variances (x/y: the larger, body axes); they grow while the DVL or depth sensor is not
    // fused. Infinite until known.
    double xy_velocity_variance_{std::numeric_limits<double>::infinity()};
    double z_variance_{std::numeric_limits<double>::infinity()};
    // odometry/filtered's frames, for the IMU mount and the pose reset.
    std::string odom_frame_;
    std::string base_frame_;

    // Supervision
    bool killed_{true};
    bool kill_seen_{false};  // the kill switch has been engaged since startup
    bool armed_{false};
    std::vector<std::string> arming_blockers_;
    std::optional<rclcpp::Time> arming_logged_;
    bool seeded_{false};
    std::optional<rclcpp::Time> reset_requested_;
    std::optional<rclcpp::Time> reset_done_;
    std::vector<std::pair<MotionCommand, std::uint64_t>> pending_commands_;
    // A reset_pose call is waiting for the EKF; rebase_yaw_ is the yaw it zeroes.
    bool rebasing_{false};
    double rebase_yaw_{0.0};
    bool failsafe_{false};
    std::string failsafe_reason_;
    bool imu_ok_{false};
    bool dvl_ok_{false};
    bool depth_ok_{false};
    std::optional<rclcpp::Time> last_update_time_;
    // The last MotionSetpoint taken up, and why it was rejected ("" if applied).
    std::uint64_t command_id_{0};
    std::string command_rejected_;

    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Range>::SharedPtr altitude_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr kill_sub_;
    rclcpp::Subscription<sub_control_interfaces::msg::MotionSetpoint>::SharedPtr motion_setpoint_sub_;

    rclcpp::Publisher<sub_control_interfaces::msg::ThrusterCommand>::SharedPtr thruster_pub_;
    rclcpp::Publisher<sub_control_interfaces::msg::Error>::SharedPtr error_pub_;
    rclcpp::Publisher<sub_control_interfaces::msg::ControllerStatus>::SharedPtr status_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr armed_pub_;

    rclcpp::Client<robot_localization::srv::SetPose>::SharedPtr set_pose_client_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_pose_srv_;
    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::StaticTransformListener> tf_listener_;
    std::optional<Eigen::Quaterniond> imu_to_base_;

    rclcpp::TimerBase::SharedPtr control_timer_;
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;
    // Last, so it is destroyed before what it reads.
    std::unique_ptr<diagnostic_updater::Updater> diagnostics_;
};

#endif  // SUB_CONTROL_SUB_CONTROL_HPP_
