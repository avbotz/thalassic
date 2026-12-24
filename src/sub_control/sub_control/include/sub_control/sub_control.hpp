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
#include "sub_control_interfaces/msg/pose_reset.hpp"
#include "sub_control_interfaces/msg/thruster_command.hpp"

#include <diagnostic_updater/diagnostic_updater.hpp>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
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

#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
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
    explicit SubControl(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
    ~SubControl() override;

   private:
    void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg, const rclcpp::MessageInfo& info);
    void imu_callback(const sensor_msgs::msg::Imu::SharedPtr msg);
    void dvl_callback(const geometry_msgs::msg::TwistWithCovarianceStamped::SharedPtr msg);
    void altitude_callback(const sensor_msgs::msg::Range::SharedPtr msg);
    void kill_callback(const std_msgs::msg::Bool::SharedPtr msg);

    void motion_setpoint_callback(const sub_control_interfaces::msg::MotionSetpoint::SharedPtr msg);

    void run();
    // Whether x/y and z are measured, logging changes.
    void update_measured(const rclcpp::Time& now);
    // Arms once released after a kill with nothing blocking it; returns whether armed.
    bool try_arm(const rclcpp::Time& now);
    void set_armed(bool armed);

    // `id` is acknowledged in control/error and control/status, but not while the pose is being re-zeroed: such a
    // command is in a frame that is about to end, and its sender has to give it again. Letting go is taken up at any
    // time.
    void apply_command(const MotionCommand& command, const std::string& source, std::uint64_t id);
    // No thrust from now on, whatever crashes or re-zeroes the pose, until a command asks for motion.
    void let_go();
    void acknowledge(std::uint64_t id, const std::string& rejected);
    // Asks the EKF to zero x, y and yaw. Stamped with run()'s cycle time so seconds_since() never sees it ahead.
    void request_pose_reset(const rclcpp::Time& now);
    void seed();
    void publish_pose_reset(bool new_run);
    void reset_pose_callback(const std::shared_ptr<std_srvs::srv::Trigger::Response>& response);
    // Re-zeroes the pose during a run, then holds in the new frame.
    void start_rebase(const rclcpp::Time& now);
    void rebase();
    void update_health();
    void publish_thrusters(const rclcpp::Time& now, const ThrusterArray& command);
    void publish_zero_thrusters(const rclcpp::Time& now);
    // What the EKF should expect of x and y until the DVL says otherwise, and take for measured while it says nothing.
    void publish_expected_velocity(const rclcpp::Time& now);
    // To the EKF, past its gate, what the DVL said of a collision.
    void pass_on_stop(const rclcpp::Time& now);
    void publish_diagnostics(const rclcpp::Time& now, const ThrusterOutput& output, const Vector6d& wrench);
    void diagnose_arming(diagnostic_updater::DiagnosticStatusWrapper& status);
    void diagnose_sensors(diagnostic_updater::DiagnosticStatusWrapper& status);
    void diagnose_thrusters(diagnostic_updater::DiagnosticStatusWrapper& status);

    // [x, y, z, roll, pitch, yaw], z in odom (depth) coordinates even while the z target is an altitude.
    Vector6d measured_pose() const;
    // measured_pose() with z the altitude while z tracks it.
    Vector6d tracked_pose() const;
    // What Hindrance goes by.
    Eigen::Vector2d pull() const;
    // Since an event this node timed itself (infinite if none, or if the clock went back).
    double seconds_since(const std::optional<rclcpp::Time>& stamp, const rclcpp::Time& now) const;
    // The vehicle's heading at `stamp` by the IMU's own reference [rad]; NaN without a reading from about then.
    double imu_heading(const rclcpp::Time& stamp) const;
    // By message stamp (see message_age()).
    double age(const std::optional<rclcpp::Time>& stamp, const rclcpp::Time& now) const;
    // The time a message describes: its stamp, or its arrival if it has none.
    rclcpp::Time stamp_of(const std_msgs::msg::Header& header) const;
    // The DVL altitude, or NaN if it is older than safety.altitude.depth_hold_after.
    double fresh_altitude(const rclcpp::Time& now) const;
    bool altitude_fresh(const rclcpp::Time& now) const;
    bool odometry_fresh(const rclcpp::Time& now) const;
    // Whether x/y velocity and z are measured. By the EKF's covariance, which catches inputs that arrive but are
    // rejected, and for x/y by the DVL's messages too, whose place expected velocities take. Without depth the DVL's
    // vertical velocity carries z for minutes, so whether that is heard is a question of its own.
    bool dvl_heard(const rclcpp::Time& now) const;
    bool dvl_measured(const rclcpp::Time& now) const;
    bool depth_heard(const rclcpp::Time& now) const;
    bool depth_measured() const;
    // Whether the EKF confirmed the pose reset, or has had long enough to (warns; reset_origin_ says which).
    bool pose_reset_over(const rclcpp::Time& now);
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
    bool straight_{true};  // it can push along x or y alone
    ThrusterArray last_command_{};
    Vector6d last_wrench_{Vector6d::Zero()};
    ThrusterOutput last_output_;

    // Latest measurements, timed by their stamps
    VehicleState state_;
    std::optional<rclcpp::Time> odom_time_;
    std::optional<rclcpp::Time> imu_time_;       // any IMU message: attitude is measured
    std::optional<rclcpp::Time> imu_rate_time_;  // the gyro rate in state_ came from the IMU
    std::optional<rclcpp::Time> dvl_time_;
    std::deque<geometry_msgs::msg::TwistWithCovarianceStamped::SharedPtr> dvl_readings_;  // the last three
    std::optional<rclcpp::Time> depth_time_;
    double altitude_{NAN};
    std::optional<rclcpp::Time> altitude_time_;
    // odometry/filtered variances (x/y: the larger, body axes); they grow while the DVL or depth sensor is not
    // fused. Infinite until known.
    double xy_velocity_variance_{std::numeric_limits<double>::infinity()};
    double z_variance_{std::numeric_limits<double>::infinity()};
    double x_variance_{0.0};
    // odometry/filtered's frames, for the IMU mount and the pose reset, and who publishes it.
    std::string odom_frame_;
    std::string base_frame_;
    PublisherId ekf_{};
    // base_link's by the IMU's own reference [rad], and odometry's yaw less that: whatever the vehicle does, only a new
    // odom frame changes it.
    double imu_yaw_{NAN};
    std::optional<double> heading_offset_;

    // Supervision
    bool killed_{true};
    bool kill_seen_{false};  // the kill switch has been engaged since startup
    bool armed_{false};
    std::vector<std::string> arming_blockers_;
    std::optional<rclcpp::Time> arming_logged_;
    bool seeded_{false};
    std::optional<rclcpp::Time> reset_requested_;
    std::optional<rclcpp::Time> reset_done_;
    // The origin of the frame odometry is in now, in the one the run's targets were given in, if it jumped.
    std::optional<Eigen::Isometry2d> frame_shift_;
    // The origin after the last reset, in the frame before it.
    Eigen::Isometry2d reset_origin_{Eigen::Isometry2d::Identity()};
    std::uint32_t pose_resets_{0};
    // A reset during a run is waiting for the EKF.
    bool rebasing_{false};
    // This process replaces one that died while armed.
    std::unique_ptr<RunMarker> marker_;
    double marked_{0.0};  // [s] since boot
    bool recovering_{false};
    // The vehicle has been asked for motion since the run's release, and since it was last let go; until then the
    // thrusters stay neutral.
    bool commanded_{false};
    bool failsafe_{false};
    std::string failsafe_reason_;
    bool imu_ok_{false};
    bool dvl_ok_{false};
    bool depth_ok_{false};
    bool depth_heard_{false};
    // x and y were last measured, or the run began, then; without them they go by dead reckoning for a while.
    std::optional<rclcpp::Time> xy_measured_time_;
    bool reckoning_{false};
    Hindrance hindrance_;
    bool held_{false};
    bool let_go_{false};  // by that, without readings: the reference goes on from the estimate
    std::optional<rclcpp::Time> last_update_time_;
    // The last MotionSetpoint taken up, and why it was rejected ("" if applied).
    std::uint64_t command_id_{0};
    std::string command_rejected_;
    std::uint64_t rejected_id_{0};

    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::Subscription<geometry_msgs::msg::TwistWithCovarianceStamped>::SharedPtr dvl_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr depth_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Range>::SharedPtr altitude_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr kill_sub_;
    rclcpp::Subscription<sub_control_interfaces::msg::MotionSetpoint>::SharedPtr motion_setpoint_sub_;

    rclcpp::Publisher<sub_control_interfaces::msg::ThrusterCommand>::SharedPtr thruster_pub_;
    rclcpp::Publisher<sub_control_interfaces::msg::Error>::SharedPtr error_pub_;
    rclcpp::Publisher<sub_control_interfaces::msg::ControllerStatus>::SharedPtr status_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr armed_pub_;
    rclcpp::Publisher<sub_control_interfaces::msg::PoseReset>::SharedPtr pose_reset_pub_;
    rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr expected_velocity_pub_;
    rclcpp::Publisher<geometry_msgs::msg::TwistWithCovarianceStamped>::SharedPtr reckoned_velocity_pub_;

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
