#include "sub_sim_sensors/sim_dvl_remapper.hpp"
#include <rclcpp/qos.hpp>

#include "geometry_msgs/msg/twist_with_covariance_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "stonefish_ros2/msg/dvl.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace sub_sim_sensors {

namespace {
// Stonefish gives zero without configured noise, which would tell the EKF the DVL is perfect.
constexpr double LEAST_VARIANCE = 1e-4;  // [(m/s)^2]
constexpr float MAX_ALTITUDE = 50.0F;    // [m]
}  // namespace

SimDVLRemapper::SimDVLRemapper(const rclcpp::NodeOptions& options) : Node("sim_dvl_remapper", options) {
    dvl_link_ = this->declare_parameter("dvl_link", "dvl_link");
    // What it adds to the velocity, as a share of it, and how far its mount is turned clockwise from dvl_link [rad].
    scale_ = this->declare_parameter("scale", 0.0);
    turn_ = this->declare_parameter("turn", 0.0);
    // Without bottom lock `gaps` times a minute on average, drawn by `seed`, for `gap` seconds each.
    const double gaps = this->declare_parameter("gaps", 0.0);
    gap_ = this->declare_parameter("gap", 0.0);
    random_.seed(this->declare_parameter<int64_t>("seed", 0));
    if (!std::isfinite(scale_) || !std::isfinite(turn_) || !(gaps >= 0.0) || !(gap_ >= 0.0) || !(gaps * gap_ < 60.0)) {
        throw std::invalid_argument(
            "scale and turn must be finite, and gaps times gap less than the minute they are in");
    }
    if (gaps * gap_ > 0.0) {
        until_gap_ = std::exponential_distribution<double>(1.0 / (60.0 / gaps - gap_));
        next_gap_ = until_gap_(random_);
    }

    subscriber_ = this->create_subscription<stonefish_ros2::msg::DVL>(
        "sim/dvl", 10, [this](const stonefish_ros2::msg::DVL& msg) { dvl_callback(msg); });

    vel_publisher_ = this->create_publisher<geometry_msgs::msg::TwistWithCovarianceStamped>(
        "dvl/velocity", rclcpp::SystemDefaultsQoS());
    altitude_publisher_ = this->create_publisher<sensor_msgs::msg::Range>("altitude", rclcpp::SystemDefaultsQoS());
}

bool SimDVLRemapper::in_gap(const double t) {
    while (next_gap_ && t >= *next_gap_ + gap_) {
        *next_gap_ += gap_ + until_gap_(random_);
    }
    return next_gap_ && t >= *next_gap_;
}

void SimDVLRemapper::dvl_callback(const stonefish_ros2::msg::DVL& msg_stonefish) {
    // Without bottom lock Stonefish reports zero velocity and an altitude of -1.
    if (msg_stonefish.altitude < 0.0 || in_gap(rclcpp::Time(msg_stonefish.header.stamp).seconds())) {
        return;
    }

    geometry_msgs::msg::TwistWithCovarianceStamped velocity_msg{};

    velocity_msg.header = msg_stonefish.header;
    velocity_msg.header.frame_id = dvl_link_;

    // dvl_link's y is to the right: what goes ahead goes to the left of a sensor that is turned clockwise.
    const auto& velocity = msg_stonefish.velocity;
    const double along = (1.0 + scale_) * std::cos(turn_), across = (1.0 + scale_) * std::sin(turn_);
    velocity_msg.twist.twist.linear.x = along * velocity.x + across * velocity.y;
    velocity_msg.twist.twist.linear.y = along * velocity.y - across * velocity.x;
    velocity_msg.twist.twist.linear.z = (1.0 + scale_) * velocity.z;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            velocity_msg.twist.covariance[i * 6 + j] = msg_stonefish.velocity_covariance[i * 3 + j];
        }
        velocity_msg.twist.covariance[i * 7] = std::max(velocity_msg.twist.covariance[i * 7], LEAST_VARIANCE);
    }

    vel_publisher_->publish(velocity_msg);

    sensor_msgs::msg::Range range;
    range.header = velocity_msg.header;
    range.radiation_type = sensor_msgs::msg::Range::ULTRASOUND;
    range.min_range = 0.05F;
    range.max_range = MAX_ALTITUDE;
    range.range = static_cast<float>(msg_stonefish.altitude);
    altitude_publisher_->publish(range);
}

}  // namespace sub_sim_sensors

RCLCPP_COMPONENTS_REGISTER_NODE(sub_sim_sensors::SimDVLRemapper)
