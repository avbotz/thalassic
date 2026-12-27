#include "pool.hpp"

#include "sub_control/sub_control.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <thread>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <rosgraph_msgs/msg/clock.hpp>

using namespace sub_control;

using namespace std::chrono_literals;
using geometry_msgs::msg::TwistWithCovarianceStamped;
using nav_msgs::msg::Odometry;
using robot_localization::srv::SetPose;
using sub_control_interfaces::msg::ControllerStatus;
using sub_control_interfaces::msg::Error;
using sub_control_interfaces::msg::PoseReset;
using sub_control_interfaces::msg::ThrusterCommand;

namespace {

constexpr std::int64_t CYCLE_NS = 20'000'000;

template <typename To>
void put(const Eigen::Vector3d& from, To& to) {
    to.x = from.x();
    to.y = from.y();
    to.z = from.z();
}

void put(const Eigen::Quaterniond& from, geometry_msgs::msg::Quaternion& to) {
    to.w = from.w();
    to.x = from.x();
    to.y = from.y();
    to.z = from.z();
}

}  // namespace

struct Pool::Ros {
    std::string space = std::format("/test_{}", getpid());  // its own, as the run marker's name has it
    rclcpp::executors::SingleThreadedExecutor executor;
    rclcpp::Node::SharedPtr world = std::make_shared<rclcpp::Node>("world", space);
    std::shared_ptr<SubControl> control;
    rclcpp::Time answered{0, 0, RCL_ROS_TIME};  // the last thruster command

    rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr kill_switch;
    rclcpp::Publisher<Odometry>::SharedPtr odometry, depth;
    rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu;
    rclcpp::Publisher<TwistWithCovarianceStamped>::SharedPtr dvl;
    rclcpp::Publisher<sensor_msgs::msg::Range>::SharedPtr altitude;
    rclcpp::Publisher<MotionSetpoint>::SharedPtr setpoints;
    rclcpp::Service<SetPose>::SharedPtr set_pose;
    rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr reset_pose;
    std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions;
};

Pool::Pool() = default;
Pool::~Pool() = default;
void Pool::SetUpTestSuite() { rclcpp::init(0, nullptr); }
void Pool::TearDownTestSuite() { rclcpp::shutdown(); }

void Pool::SetUp() {
    ros_ = std::make_unique<Ros>();
    const auto& world = ros_->world;
    const rclcpp::QoS latched = rclcpp::QoS(10).transient_local();
    const rclcpp::SensorDataQoS sensor;
    ros_->clock = world->create_publisher<rosgraph_msgs::msg::Clock>("/clock", 10);
    ros_->kill_switch = world->create_publisher<std_msgs::msg::Bool>("kill_switch", rclcpp::QoS(1).transient_local());
    ros_->depth = world->create_publisher<Odometry>("odometry/depth", sensor);
    ros_->imu = world->create_publisher<sensor_msgs::msg::Imu>("imu/data", sensor);
    ros_->dvl = world->create_publisher<TwistWithCovarianceStamped>("dvl/velocity", sensor);
    ros_->altitude = world->create_publisher<sensor_msgs::msg::Range>("altitude", sensor);
    ros_->setpoints = world->create_publisher<MotionSetpoint>("motion_setpoint", 10);
    ros_->reset_pose = world->create_client<std_srvs::srv::Trigger>("sub_control/reset_pose");
    ros_->subscriptions = {
        world->create_subscription<ThrusterCommand>("control/thrusters", 50,
                                                    [this](const ThrusterCommand& msg) {
                                                        thrust_ = msg.command;
                                                        ros_->answered = rclcpp::Time(msg.header.stamp, RCL_ROS_TIME);
                                                    }),
        world->create_subscription<ControllerStatus>("control/status", 50,
                                                     [this](const ControllerStatus& msg) { status = msg; }),
        world->create_subscription<Error>("control/error", 50, [this](const Error& msg) { error = msg; }),
        world->create_subscription<std_msgs::msg::Bool>("control/armed", latched,
                                                        [this](const std_msgs::msg::Bool& msg) { armed = msg.data; }),
        world->create_subscription<PoseReset>("control/pose_reset", latched,
                                              [this](const PoseReset& msg) { resets.push_back(msg); }),
        world->create_subscription<TwistWithCovarianceStamped>("control/reckoned_velocity", sensor,
                                                               [this](const TwistWithCovarianceStamped& msg) {
                                                                   reckoned_ = {msg.twist.twist.linear.x,
                                                                                msg.twist.twist.linear.y, 0.0};
                                                               }),
        world->create_subscription<diagnostic_msgs::msg::DiagnosticArray>(
            "/diagnostics", 10,
            [this](const diagnostic_msgs::msg::DiagnosticArray& msg) {
                for (const auto& task : msg.status) {
                    diagnostics[task.name.substr(task.name.rfind(": ") + 2)] = task.message;
                }
            }),
    };
    ros_->executor.add_node(world);
    start_ekf();
    kill(true);
    start_node();
}

// DDS takes a moment to join a new process to the others, which simulated time does not wait for.
void Pool::connect() {
    const auto joined = [this] {
        const auto heard = [](const auto&... publishers) {
            return ((publishers->get_subscription_count() > 0) && ...);
        };
        return heard(ros_->clock, ros_->kill_switch, ros_->odometry, ros_->depth, ros_->imu, ros_->dvl, ros_->altitude,
                     ros_->setpoints) &&
               std::ranges::all_of(ros_->subscriptions, [](const auto& s) { return s->get_publisher_count() > 0; }) &&
               ros_->reset_pose->service_is_ready() &&
               (!ros_->set_pose || ros_->control->count_services(ros_->space + "/set_pose") > 0);
    };
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!joined()) {
        ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "sub_control does not find its topics";
        std::this_thread::sleep_for(1ms);
    }
    ros_->executor.spin_some();
}

void Pool::TearDown() {
    stop_node();
    ros_.reset();
}

void Pool::kill(bool killed) {
    std_msgs::msg::Bool msg;
    msg.data = killed_ = killed;
    ros_->kill_switch->publish(msg);
}

void Pool::release() {
    kill(true);
    fly(0.5);
    const std::size_t before = resets.size();
    kill(false);
    ASSERT_TRUE(until([&] { return resets.size() > before; })) << diagnostics["arming"];
    ASSERT_TRUE(resets.back().new_run);
}

void Pool::release_at_depth(double depth) {
    hull.state.position.z() = -depth;
    release();
    go({0.0, 0.0, -depth, 0.0});
    fly(8.0);
}

bool Pool::set(const std::map<std::string, double>& parameters) {
    std::vector<rclcpp::Parameter> all;
    for (const auto& [name, value] : parameters) {
        all.emplace_back(name, value);
    }
    return ros_->control->set_parameters_atomically(all).successful;
}

double Pool::get(const std::string& parameter) const { return ros_->control->get_parameter(parameter).as_double(); }

bool Pool::ask_for_pose_reset() {
    auto answer = ros_->reset_pose->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
    return until([&] { return answer.wait_for(0s) == std::future_status::ready; }, 1.0) && answer.get()->success;
}

MotionSetpoint Pool::to(const Target& target, double speed) {
    MotionSetpoint msg;
    msg.mode.fill(POSITION);
    msg.position = {target.x, target.y, target.z, 0.0, 0.0, target.yaw};
    msg.speed = speed;
    return msg;
}

MotionSetpoint Pool::nothing() {
    MotionSetpoint msg;
    msg.mode.fill(EFFORT);
    return msg;
}

std::uint64_t Pool::send(MotionSetpoint msg) {
    msg.header.stamp = rclcpp::Time(time_ns_, RCL_ROS_TIME);
    msg.id = ++id_;
    ros_->setpoints->publish(msg);
    cycle();
    return id_;
}

void Pool::cycle() {
    hull.step(thrust_, DT);
    time_ns_ += CYCLE_NS;
    estimate();
    sense();
    rosgraph_msgs::msg::Clock clock;
    clock.clock = rclcpp::Time(time_ns_, RCL_ROS_TIME);
    ros_->clock->publish(clock);
    // sub_control answers each tick of its clock with a thruster command.
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (ros_->control && ros_->answered.nanoseconds() != time_ns_) {
        ros_->executor.spin_some();
        ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "sub_control does not run";
    }
    ros_->executor.spin_some();
    check_laws();
}

void Pool::fly(double seconds) {
    most(seconds, [] { return 0.0; });
}

bool Pool::until(const std::function<bool()>& done, double limit) {
    for (double t = 0.0; t < limit && !done() && !HasFatalFailure(); t += DT) {
        cycle();
    }
    return done();
}

double Pool::most(double seconds, const std::function<double()>& what) {
    double most = what();
    for (int k = static_cast<int>(std::round(seconds / DT)); k > 0 && !HasFatalFailure(); --k) {
        cycle();
        most = std::max(most, what());
    }
    return most;
}

bool Pool::pushing() const {
    return std::ranges::any_of(thrust_, [](double command) { return command != 0.0; });
}

bool Pool::still(double seconds) {
    return most(seconds, [this] { return pushing() ? 1.0 : 0.0; }) == 0.0;
}

bool Pool::says(const std::string& diagnostic, const std::string& words) {
    return diagnostics[diagnostic].find(words) != std::string::npos;
}

double Pool::tilt() const { return std::max(std::fabs(hull.rpy().x()), std::fabs(hull.rpy().y())); }

Pool::Target Pool::place() const {
    const Eigen::Isometry2d pose = odom_.inverse() * hull.above();
    return {pose.translation().x(), pose.translation().y(), hull.state.position.z(), yaw_of(pose)};
}

double Pool::distance(const Target& target) const {
    const Target at = place();
    return Eigen::Vector3d(at.x - target.x, at.y - target.y, at.z - target.z).norm();
}

void Pool::start_ekf(bool with_set_pose) {
    ros_->odometry = ros_->world->create_publisher<Odometry>("odometry/filtered", 10);
    ros_->set_pose.reset();
    estimate_at(Eigen::Isometry2d::Identity());
    if (with_set_pose) {
        ros_->set_pose = ros_->world->create_service<SetPose>(
            "set_pose", [this](const std::shared_ptr<SetPose::Request> request, std::shared_ptr<SetPose::Response>) {
                EXPECT_EQ(request->pose.header.frame_id, "odom");
                EXPECT_EQ(rclcpp::Time(request->pose.header.stamp).nanoseconds(), time_ns_);
                const auto& p = request->pose.pose.pose.position;
                const auto& q = request->pose.pose.pose.orientation;
                Eigen::Isometry2d pose = Eigen::Isometry2d::Identity();
                pose.translate(Eigen::Vector2d(p.x, p.y)).rotate(rpy_from_quaternion({q.w, q.x, q.y, q.z}).z());
                estimate_at(pose);
            });
    }
    if (ros_->control) {
        connect();
    }
}

const std::vector<std::string>& Pool::thruster_names() {
    static const std::vector<std::string> names{"fwd_port_vert",  "fwd_stbd_vert",  "aft_port_vert",  "aft_stbd_vert",
                                                "fwd_port_horiz", "fwd_stbd_horiz", "aft_port_horiz", "aft_stbd_horiz"};
    return names;
}

void Pool::break_thruster(int thruster, bool broken, bool told) {
    hull.effectiveness[thruster] = broken ? 0.0 : 1.0;
    if (told) {
        ASSERT_TRUE(set("thrusters." + thruster_names()[thruster] + ".health", hull.effectiveness[thruster]));
    }
}

void Pool::start_node(const std::map<std::string, double>& parameters) {
    std::vector<double> positions, directions;
    std::vector<bool> reversed;
    for (const ThrusterGeometry& thruster : marlin_thrusters()) {
        positions.insert(positions.end(), thruster.position.begin(), thruster.position.end());
        directions.insert(directions.end(), thruster.direction.begin(), thruster.direction.end());
        reversed.push_back(thruster.reversed);
    }
    std::vector<rclcpp::Parameter> all = {
        {"use_sim_time", true},
        {"allocation.thruster_positions", positions},
        {"allocation.thruster_directions", directions},
        {"allocation.thruster_reversed", reversed},
        {"thruster_names", thruster_names()},
    };
    for (const auto& [name, value] : parameters) {
        all.emplace_back(name, value);
    }
    const std::string settings = CONTROL_CONFIG;
    ros_->control = std::make_shared<SubControl>(
        rclcpp::NodeOptions()
            .parameter_overrides(all)
            .use_clock_thread(false)  // the clock takes its turn with the rest
            .arguments({"--ros-args", "-r", "__ns:=" + ros_->space, "--params-file", settings + "/vehicle.yaml",
                        "--params-file", settings + "/gains.yaml"}));
    ros_->executor.add_node(ros_->control);
    connect();
    kill(killed_);  // a latched message comes to a new node when it likes
    ros_->executor.spin_some();
}

void Pool::stop_node() {
    if (ros_->control) {
        ros_->executor.remove_node(ros_->control);
        ros_->control.reset();
        thrust_.fill(0.0);  // the board stops them within half a second
        last_thrust_.fill(0.0);
        armed = false;
    }
}

// All that a crash leaves is the run marker, which an orderly end removes. It is kept by the wall clock.
void Pool::crash() {
    std::this_thread::sleep_for(120ms);
    cycle();
    const std::string prefix = "sub_control." + ros_->space.substr(1) + ".";
    std::filesystem::path marker;
    for (const auto& file : std::filesystem::directory_iterator("/dev/shm")) {
        if (file.path().filename().string().starts_with(prefix)) {
            marker = file.path();
        }
    }
    ASSERT_FALSE(marker.empty()) << "no run marker";
    const std::filesystem::path kept = std::filesystem::temp_directory_path() / marker.filename();
    std::filesystem::copy_file(marker, kept, std::filesystem::copy_options::overwrite_existing);
    stop_node();
    std::filesystem::copy_file(kept, marker);
    std::filesystem::remove(kept);
}

void Pool::estimate_at(const Eigen::Isometry2d& pose) {
    odom_ = hull.above() * pose.inverse();
    odom_since_ = 1e-9 * static_cast<double>(time_ns_);
    drift_.setZero();
}

void Pool::estimate() {
    velocity_ = hull.state.linear_velocity;
    if (!sensors.dvl) {
        const Eigen::Vector3d wrong = hull.state.orientation * (reckoned_ - velocity_);
        drift_ += DT * (odom_.rotation().transpose() * wrong.head<2>());
        velocity_.head<2>() = reckoned_.head<2>();
    }
    reckoned_.setZero();
    since_dvl_ = sensors.dvl ? 0.0 : since_dvl_ + DT;
    since_depth_ = sensors.depth ? 0.0 : since_depth_ + DT;
}

void Pool::sense() {
    const rclcpp::Time now(time_ns_, RCL_ROS_TIME);
    const bool spoilt = garbled && (time_ns_ / CYCLE_NS) % 2 == 0;
    const Target seen = place();

    Odometry odometry;
    odometry.header.stamp = now;
    odometry.header.frame_id = "odom";
    odometry.child_frame_id = "base_link";
    put(Eigen::Vector3d(spoilt ? NAN : seen.x + drift_.x(), seen.y + drift_.y(), seen.z), odometry.pose.pose.position);
    put(quaternion_from_rpy({hull.rpy().x(), hull.rpy().y(), seen.yaw}), odometry.pose.pose.orientation);
    put(velocity_, odometry.twist.twist.linear);
    put(hull.state.angular_velocity, odometry.twist.twist.angular);
    odometry.pose.covariance[0] = odometry.pose.covariance[7] = 0.01 + 0.02 * since_dvl_;
    // It is sure of z for as long as it has either depth or the DVL.
    odometry.pose.covariance[14] = unsure_of_depth ? 0.5 : 0.002 + 0.04 * std::min(since_dvl_, since_depth_);
    odometry.twist.covariance[0] = odometry.twist.covariance[7] = 0.005 + 0.02 * since_dvl_;
    if (sensors.depth) {
        ros_->depth->publish(odometry);
    }
    if (sensors.ekf) {
        ros_->odometry->publish(odometry);
    }
    if (sensors.imu) {
        sensor_msgs::msg::Imu imu;
        imu.header.stamp = now;
        imu.header.frame_id = "base_link";
        put(hull.state.orientation, imu.orientation);  // its heading is the pool's, whatever the EKF's is
        put(hull.state.angular_velocity, imu.angular_velocity);
        imu.orientation.w = spoilt ? NAN : imu.orientation.w;
        ros_->imu->publish(imu);
    }
    if (sensors.dvl) {
        TwistWithCovarianceStamped dvl;
        dvl.header.stamp = now;
        dvl.header.frame_id = "dvl_link";
        put(hull.state.linear_velocity, dvl.twist.twist.linear);
        ros_->dvl->publish(dvl);
    }
    if (sensors.dvl && sensors.altitude) {
        sensor_msgs::msg::Range range;
        range.header.stamp = now;
        range.min_range = 0.05F;
        range.max_range = 50.0F;
        range.range = static_cast<float>(seen.z - bottom);
        ros_->altitude->publish(range);
    }
}

// What holds in every cycle of every test.
void Pool::check_laws() {
    double current = 0.0;
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        ASSERT_TRUE(std::isfinite(thrust_[t])) << "thruster " << t;
        ASSERT_LE(std::fabs(thrust_[t]), 1.0) << "thruster " << t;
        if (thrust_[t] != 0.0) {  // it may stop at once
            ASSERT_LE(std::fabs(thrust_[t] - last_thrust_[t]), 4.0 * DT + 1e-9) << "thruster " << t << " jumps";
        }
        current += thruster_current(thrust_[t], marlin_thrusters()[t].reversed);
    }
    last_thrust_ = thrust_;
    ASSERT_LE(current, 60.0 + 1e-6) << "[A] together";
    ASSERT_FALSE(killed_ && pushing()) << "it pushes while killed";
    ASSERT_FALSE(!armed && pushing()) << "it pushes without being armed";
    ASSERT_FALSE(status.let_go && pushing()) << "it pushes though it was let go";
}
