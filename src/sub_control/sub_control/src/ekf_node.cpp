#include <memory>

#include <lifecycle_msgs/msg/state.hpp>
#include <rclcpp/rclcpp.hpp>
#include <robot_localization/ros_filter_types.hpp>

// robot_localization's EKF. Its own executable does nothing until somebody activates it, after each crash too.
int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    const auto options = rclcpp::NodeOptions().arguments({"ekf_filter_node"}).clock_type(RCL_ROS_TIME);
    const auto ekf = std::make_shared<robot_localization::RosEkf>(options);
    ekf->configure();
    if (ekf->activate().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
        return 1;
    }
    rclcpp::spin(ekf->get_node_base_interface());
    rclcpp::shutdown();
}
