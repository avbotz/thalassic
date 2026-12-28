#include "fixture.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <thread>

#include <std_msgs/msg/bool.hpp>
#include <sub_control_interfaces/msg/controller_status.hpp>
#include <sub_control_interfaces/msg/pose_reset.hpp>
#include <sub_vision_interfaces/msg/focus.hpp>
#include <sub_vision_interfaces/msg/prop_array.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

#include "behaviortree_cpp/xml_parsing.h"
#include "sub_mission/mission_node.hpp"
#include "sub_mission/trees.hpp"

using namespace std::chrono_literals;
using sub_control_interfaces::msg::ControllerStatus;
using sub_control_interfaces::msg::Error;
using sub_control_interfaces::msg::PoseReset;
using sub_driver_interfaces::srv::LaunchTorpedo;
using sub_driver_interfaces::srv::SetDropper;
using sub_driver_interfaces::srv::SetGrabber;
using sub_mission::MissionNode;
using sub_vision_interfaces::msg::Focus;
using sub_vision_interfaces::msg::PropArray;

namespace {

constexpr std::int64_t TICK_NS = 50'000'000;
constexpr double SERVO_TIME = 1.0;  // [s]

struct Tool {
    const char* name;
    double x, y, z;
};
constexpr Tool TOOLS[] = {
    {"dropper_0_link", -0.3575, 0.193, -0.115},      {"dropper_1_link", -0.3575, 0.225, -0.115},
    {"torpedo_0_link", 0.35, -0.009676, -0.05146},   {"torpedo_1_link", 0.35, 0.010095, -0.05146},
    {"grasp_link", -0.350735, -0.073819, -0.241335}, {"front_camera_link", 0.33, 0.0, 0.16631},
    {"down_camera_link", -0.22841, 0.078914, -0.12},
};

template <typename Message>
std::vector<Message> take_all(rclcpp::Subscription<Message>& subscription) {
    std::vector<Message> messages;
    rclcpp::MessageInfo info;
    for (Message msg; subscription.take(msg, info);) {
        messages.push_back(msg);
    }
    return messages;
}

bool lets_go_of_all(const MotionSetpoint& msg) {
    return std::ranges::all_of(msg.mode, [](const auto mode) { return mode == MotionSetpoint::EFFORT; }) &&
           std::ranges::all_of(msg.effort, [](const double effort) { return effort == 0.0; });
}

Place place_of(const Prop& prop) {
    const auto& position = prop.pose.pose.position;
    const auto& orientation = prop.pose.pose.orientation;
    return {position.x, position.y, 2.0 * std::atan2(orientation.z, orientation.w), position.z};
}

std::filesystem::path scratch(const std::string& name) {
    // Per process: two runs of the tests at a time would take up each other's missions.
    const std::filesystem::path directory =
        std::filesystem::path(::testing::TempDir()) / ("sub_mission_test_" + std::to_string(getpid()));
    std::filesystem::create_directories(directory);
    return directory / name;
}

std::filesystem::path checkpoints() { return std::format("/dev/shm/sub_mission_test_{}", getpid()); }

void write_parameters(const std::string& file, const std::vector<rclcpp::Parameter>& parameters) {
    std::ofstream yaml(file);
    yaml << "/**:\n  ros__parameters:\n";
    for (const rclcpp::Parameter& parameter : parameters) {
        const std::string value = parameter.value_to_string();
        yaml << "    " << parameter.get_name() << ": "
             << (value == "[]"   ? "['']"
                 : value.empty() ? "''"
                                 : value)
             << '\n';
    }
}

}

struct MissionTest::Ros {
    rclcpp::Node::SharedPtr world = std::make_shared<rclcpp::Node>("world");
    std::shared_ptr<MissionNode> mission;
    rclcpp::executors::SingleThreadedExecutor executor;
    rclcpp::TimerBase::SharedPtr tick, status_timer;

    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr kill_switch;
    rclcpp::Publisher<PoseReset>::SharedPtr pose_reset;
    rclcpp::Publisher<ControllerStatus>::SharedPtr control_status;
    ControllerStatus last_control_status;
    rclcpp::Publisher<Error>::SharedPtr control_error;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odometry;
    rclcpp::Publisher<PropArray>::SharedPtr vision;
    rclcpp::Publisher<tf2_msgs::msg::TFMessage>::SharedPtr tools;
    rclcpp::Publisher<MotionSetpoint>::SharedPtr panel;
    rclcpp::Subscription<MotionSetpoint>::SharedPtr commands;
    rclcpp::Subscription<MissionStatus>::SharedPtr status;
    rclcpp::Subscription<Focus>::SharedPtr focus;
    rclcpp::Service<LaunchTorpedo>::SharedPtr launch_torpedo;
    rclcpp::Service<SetDropper>::SharedPtr set_dropper;
    rclcpp::Service<SetGrabber>::SharedPtr set_grabber;
};

class Resources : public ::testing::Environment {
   public:
    void SetUp() override;
    void TearDown() override {
        std::filesystem::remove_all(scratch("").parent_path());
        std::filesystem::remove_all(checkpoints());
    }
};

const auto* const resources = ::testing::AddGlobalTestEnvironment(new Resources);

void Resources::SetUp() {
    // Or a running simulator would set the clock; here, as `pixi run` undoes what is exported before it.
    setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "OFF", 1);
    TearDown();
    const std::filesystem::path prefix = scratch("prefix"),
                                index = prefix / "share/ament_index/resource_index/packages";
    std::filesystem::create_directories(index);
    std::filesystem::create_directories(prefix / "share/sub_mission");
    std::ofstream(index / "sub_mission").flush();
    std::filesystem::create_directory_symlink(SUB_MISSION_RESOURCES, prefix / "share/sub_mission/resources");
    const char* others = std::getenv("AMENT_PREFIX_PATH");
    setenv("AMENT_PREFIX_PATH", (prefix.string() + ":" + (others != nullptr ? others : "")).c_str(), 1);
}

std::map<std::string, double> MissionTest::sizes() {
    std::map<std::string, double> sizes;
    std::ifstream file(SIZES_FILE);
    std::string name;
    for (double size = 0.0; file >> name >> size;) {
        sizes[name] = size;
    }
    return sizes;
}

MissionTest::MissionTest() = default;
MissionTest::~MissionTest() = default;

std::string MissionTest::node_models() {
    rclcpp::init(0, nullptr);
    BT::BehaviorTreeFactory factory;
    rclcpp::Node node("models");
    sub_mission::Mission mission(node);
    sub_mission::register_nodes(factory, mission);
    const std::string models = BT::writeTreeNodesModelXML(factory);
    rclcpp::shutdown();
    return models;
}

void MissionTest::TearDown() {
    if (HasFailure() && course) {
        std::cout << "The last run:\n" << story << course->referee.report();
    }
    ros_.reset();
    if (rclcpp::ok()) {
        rclcpp::shutdown();
    }
    alarm(0);
}

const Referee& MissionTest::fly(const Scenario& scenario) {
    start(scenario);
    release();
    std::vector<double> crashes = scenario.crashes;
    while (course->time < scenario.run_time && tick() && !ended()) {
        if (!crashes.empty() && course->time > crashes.front()) {
            crashes.erase(crashes.begin());
            crash();
            pass(3.0);
            replace();
        }
    }
    course->referee.end();
    if (!ended()) {
        interrupt();
    }
    return course->referee;
}

bool MissionTest::run(const std::string& tree, Scenario scenario) {
    scenario.mission = tree;
    silent.insert("control/error");
    start(scenario);
    course->hull.pose.z = -1.0;
    tick();
    release();
    pass(0.3);
    silent.erase("control/error");
    until([this] { return ended(); }, scenario.run_time);
    return status.state == MissionStatus::SUCCEEDED;
}

void MissionTest::start(const Scenario& scenario) {
    failures_before_ = ::testing::UnitTest::GetInstance()->current_test_info()->result()->total_part_count();
    ros_.reset();
    course = std::make_unique<Course>(scenario);
    status = MissionStatus();
    commands.clear();
    servos.clear();
    answers_.clear();
    last_reset_.reset();
    spent_.clear();
    lost_in.clear();
    story.clear();
    origin_ = {};
    killed_ = true;
    armed_ = false;
    let_go_ = true;
    silent_until_ = 0.0;
    run_is_over_ = ended_ = false;
    surfacing_ = false;
    std::filesystem::remove_all(checkpoints());
    launch();
}

void MissionTest::release() {
    commands.clear();
    run_is_over_ = ended_ = false;
    killed_ = false;
    armed_ = true;
    say_killed();
    reset_pose(true);
}

bool MissionTest::tick() {
    if (is_broken()) {
        return false;
    }
    if (ros_->mission) {
        ros_->tick->execute_callback(std::make_shared<rcl_timer_call_info_t>());
        listen();
    }
    course->step();
    time_ns_ += TICK_NS;
    answer();
    speak();
    check_tick();
    return !is_broken();
}

void MissionTest::pass(const double seconds) {
    for (int k = static_cast<int>(std::round(seconds / DT)); k > 0 && tick(); --k) {
    }
}

bool MissionTest::until(const std::function<bool()>& done, const double limit) {
    for (double t = 0.0; t < limit && !done() && tick(); t += DT) {
    }
    return done();
}

void MissionTest::note(const std::string& event) {
    story += std::format("{:.1f} s  {}, in {}\n", course->time, event, status.task.empty() ? "no task" : status.task);
}

// What was said between two ticks is known before the next.
void MissionTest::hear() {
    if (ros_->mission) {
        ros_->executor.spin_some();
    }
}

void MissionTest::kill() {
    note("killed");
    killed_ = true;
    armed_ = false;
    say_killed();
    course->hull.let_go();
    let_go_ = true;
    run_is_over_ = true;
    listen();
}

void MissionTest::say_killed() {
    std_msgs::msg::Bool killed;
    killed.data = killed_;
    if (!silent.contains("kill_switch")) {
        ros_->kill_switch->publish(killed);
    }
    hear();
}

void MissionTest::say_again() {
    say_killed();
    if (last_reset_ && !silent.contains("control/pose_reset")) {
        ros_->pose_reset->publish(*last_reset_);
    }
    hear();
}

void MissionTest::reset_pose(const bool new_run) {
    note(new_run ? "released" : "the pose is zeroed");
    PoseReset msg;
    msg.header.stamp = rclcpp::Time(time_ns_ + 1, RCL_ROS_TIME);
    msg.count = ++resets_;
    msg.new_run = new_run;
    const Place at = course->hull.estimate, before = course_to_mission({at.x, at.y, at.yaw});
    msg.x = before.x;
    msg.y = before.y;
    msg.yaw = before.yaw;
    origin_ = {at.x, at.y, at.yaw};
    course->hull.hold();
    last_reset_ = msg;
    if (!silent.contains("control/pose_reset")) {
        ros_->pose_reset->publish(msg);
    }
    hear();
    if (new_run && ros_->mission) {
        listen();
        run_time_ = parameter("run_time").as_double();
    }
}

void MissionTest::lose_sub_control(const double seconds) {
    note("sub_control is gone");
    silent_until_ = course->time + seconds;
    course->hull.let_go();
}

void MissionTest::crash() {
    note("the mission's process dies");
    // A crash would not halt the tree, nor write that into the checkpoint, as end_process() does.
    const std::filesystem::path kept = scratch("kept");
    std::filesystem::copy(checkpoints(), kept);
    end_process();
    std::filesystem::remove_all(checkpoints());
    std::filesystem::copy(kept, checkpoints());
    std::filesystem::remove_all(kept);
}

void MissionTest::end_process() {
    ros_->executor.remove_node(ros_->mission);
    ros_->tick.reset();
    ros_->status_timer.reset();
    ros_->mission.reset();
    answers_.clear();
}

void MissionTest::replace() {
    note("another one takes over");
    launch();
}

void MissionTest::restart_vision() {
    note("sub_vision starts again");
    ros_->vision = ros_->world->create_publisher<PropArray>("vision/props", 10);
    while (ros_->vision->get_subscription_count() == 0) {
        std::this_thread::sleep_for(1ms);
    }
}

void MissionTest::interrupt() {
    note("interrupted");
    ros_->mission->shut_down();
    listen();
    end_process();
}

rcl_interfaces::msg::SetParametersResult MissionTest::set(const std::vector<rclcpp::Parameter>& parameters) {
    const auto result = ros_->mission->set_parameters_atomically(parameters);
    listen();
    return result;
}

rclcpp::Parameter MissionTest::parameter(const std::string& name) const { return ros_->mission->get_parameter(name); }

void MissionTest::command(MotionSetpoint msg, const bool heard) {
    msg.id = 0;
    if (heard) {
        ros_->panel->publish(msg);
    }
    obey(msg);
}

std::uint8_t MissionTest::task(const std::string& name) const {
    const auto found = std::ranges::find(status.tasks, name, &TaskStatus::name);
    return found != status.tasks.end() ? found->state : std::uint8_t{TaskStatus::PENDING};
}

bool MissionTest::warns(const std::string& words) const {
    return std::ranges::any_of(status.warnings,
                               [&](const auto& warning) { return warning.find(words) != std::string::npos; });
}

bool MissionTest::holds() const {
    constexpr auto HOLD = MotionSetpoint::HOLD, LEVEL = MotionSetpoint::POSITION;
    return !commands.empty() && commands.back().mode == std::array{HOLD, HOLD, HOLD, LEVEL, LEVEL, HOLD} &&
           commands.back().position[3] == 0.0 && commands.back().position[4] == 0.0;
}

bool MissionTest::lets_go() const { return !commands.empty() && lets_go_of_all(commands.back()); }

void MissionTest::launch() {
    alarm(60);  // s: a tick that never ends ends the tests
    const Scenario& scenario = course->scenario;
    sub_mission::MissionParameters parameters;
    parameters.mission = scenario.mission;
    if (scenario.mission.starts_with('<')) {
        parameters.mission = scratch("tree.xml");
        std::ofstream(parameters.mission)
            << R"(<root BTCPP_format="4" main_tree_to_execute="Test"><BehaviorTree ID="Test">)" << scenario.mission
            << "</BehaviorTree></root>";
    }
    const auto other = [](const std::string& role) { return role == "SURVEY" ? "SEARCH" : "SURVEY"; };
    parameters.role = scenario.role;
    parameters.left_role =
        scenario.mirrored && !scenario.left_role.empty() ? other(scenario.left_role) : scenario.left_role;
    parameters.start_heading = !scenario.heading_known ? NAN : scenario.mirrored ? -course->bearing : course->bearing;
    parameters.run_time = scenario.run_time;
    parameters.capabilities = scenario.capabilities;
    parameters.ceiling = scenario.ceiling;
    parameters.floor = scenario.floor;
    parameters.obstacles = OBSTACLES;
    for (const auto& [name, size] : sizes()) {
        const bool other_side = scenario.mirrored && name.ends_with("_y");
        parameters.sizes.push_back(name + " " + std::to_string(other_side ? -size : size));
    }
    parameters.groot_port = 0;

    ros_.reset();
    if (rclcpp::ok()) {
        rclcpp::shutdown();
    }
    std::vector<const char*> arguments = {"mission", "--ros-args", "-p", "use_sim_time:=true"};
    if (std::getenv("MISSION_LOG") == nullptr) {
        arguments.insert(arguments.end(), {"--log-level", "sub_mission:=fatal"});
    }
    const std::string file = scratch("parameters.yaml");
    write_parameters(file, parameters.as_ros());
    arguments.insert(arguments.end(), {"--params-file", file.c_str()});
    rclcpp::init(static_cast<int>(arguments.size()), arguments.data());
    ros_ = std::make_unique<Ros>();
    connect();
    speak();
    listen();
}

void MissionTest::connect() {
    const auto& world = ros_->world;
    const rclcpp::QoS latched = rclcpp::QoS(10).transient_local();
    ros_->kill_switch = world->create_publisher<std_msgs::msg::Bool>("kill_switch", rclcpp::QoS(1).transient_local());
    ros_->pose_reset = world->create_publisher<PoseReset>("control/pose_reset", rclcpp::QoS(1).transient_local());
    ros_->control_status = world->create_publisher<ControllerStatus>("control/status", 10);
    ros_->control_error = world->create_publisher<Error>("control/error", 10);
    ros_->odometry = world->create_publisher<nav_msgs::msg::Odometry>("odometry/filtered", 10);
    ros_->vision = world->create_publisher<PropArray>("vision/props", 10);
    ros_->tools = world->create_publisher<tf2_msgs::msg::TFMessage>("/tf_static", rclcpp::QoS(10).transient_local());
    ros_->panel = world->create_publisher<MotionSetpoint>("motion_setpoint", 10);
    ros_->commands = world->create_subscription<MotionSetpoint>("motion_setpoint", 100, [](const MotionSetpoint&) {});
    ros_->status = world->create_subscription<MissionStatus>("mission/status", rclcpp::QoS(100).transient_local(),
                                                             [](const MissionStatus&) {});
    ros_->focus = world->create_subscription<Focus>("vision/focus", latched, [](const Focus&) {});
    if (drivers != Drivers::ARE_MISSING) {
        ros_->launch_torpedo = world->create_service<LaunchTorpedo>(
            "launch_torpedo", [](const LaunchTorpedo::Request::SharedPtr, LaunchTorpedo::Response::SharedPtr) {});
        ros_->set_dropper = world->create_service<SetDropper>(
            "set_dropper", [](const SetDropper::Request::SharedPtr, SetDropper::Response::SharedPtr) {});
        ros_->set_grabber = world->create_service<SetGrabber>(
            "set_grabber", [](const SetGrabber::Request::SharedPtr, SetGrabber::Response::SharedPtr) {});
    }

    std::filesystem::create_directories(checkpoints());
    ros_->mission = std::make_shared<MissionNode>(checkpoints());
    ros_->executor.add_node(ros_->mission);
    ros_->mission->for_each_callback_group([this](const rclcpp::CallbackGroup::SharedPtr& group) {
        group->find_timer_ptrs_if([this](const rclcpp::TimerBase::SharedPtr& timer) {
            timer->cancel();
            // The mission ticks by simulated time, and reports by a steady clock.
            (timer->is_steady() ? ros_->status_timer : ros_->tick) = timer;
            return false;
        });
    });

    const auto joined = [this] {
        const auto heard = [](const auto&... publishers) {
            return ((publishers->get_subscription_count() > 0) && ...);
        };
        const auto found = [this](const auto&... services) {
            return ((!services || ros_->mission->count_services(services->get_service_name()) > 0) && ...);
        };
        return heard(ros_->kill_switch, ros_->pose_reset, ros_->control_status, ros_->control_error, ros_->odometry,
                     ros_->vision, ros_->tools, ros_->panel) &&
               ros_->commands->get_publisher_count() > 1 && ros_->status->get_publisher_count() > 0 &&
               ros_->focus->get_publisher_count() > 0 &&
               found(ros_->launch_torpedo, ros_->set_dropper, ros_->set_grabber);
    };
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!joined()) {
        ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "the mission does not find its topics";
        std::this_thread::sleep_for(1ms);
    }

    tf2_msgs::msg::TFMessage tools;
    for (const auto& [name, x, y, z] : TOOLS) {
        geometry_msgs::msg::TransformStamped tool;
        tool.header.frame_id = "marlin_v3/base_link";
        tool.child_frame_id = std::string("marlin_v3/") + name;
        tool.transform.translation.x = x;
        tool.transform.translation.y = course->scenario.mirrored ? -y : y;
        tool.transform.translation.z = z;
        tools.transforms.push_back(tool);
    }
    ros_->tools->publish(tools);
    say_again();
}

void MissionTest::listen() {
    for (const MissionStatus& msg : take_all(*ros_->status)) {
        if (msg.state == MissionStatus::WAITING) {
            waiting_status = msg;
            ASSERT_EQ(msg.elapsed, 0.0);
        } else {
            ASSERT_NEAR(msg.elapsed + msg.time_left, run_time_, 0.01);
        }
        if (!ended_) {
            status = msg;
        }
        ended_ = ended_ || (msg.state != MissionStatus::WAITING && msg.state != MissionStatus::RUNNING);
    }
    for (const Focus& msg : take_all(*ros_->focus)) {
        focus = msg.props;
    }
    for (const MotionSetpoint& msg : take_all(*ros_->commands)) {
        if (msg.id != 0) {
            check_command(msg);
            commands.push_back(msg);
            obey(msg);
        }
    }
    const auto serve = [this]<typename Service>(rclcpp::Service<Service>* service, const auto& name) {
        typename Service::Request request;
        rmw_request_id_t id;
        while (service != nullptr && service->take_request(request, id)) {
            ask(name(request), request.open, [service, id](const bool success) mutable {
                typename Service::Response response;
                response.success = success;
                service->send_response(id, response);
            });
        }
    };
    serve(ros_->launch_torpedo.get(),
          [](const auto& request) { return "torpedo_" + std::to_string(request.torpedo_id); });
    serve(ros_->set_dropper.get(), [](const auto& request) { return "marker_" + std::to_string(request.dropper_id); });
    serve(ros_->set_grabber.get(), [](const auto&) { return std::string("grabber"); });
}

void MissionTest::ask(const std::string& payload, const bool open, std::function<void(bool)> respond) {
    servos.push_back((open ? "open " : "close ") + payload);
    if (open && payload != "grabber") {
        check_shot(payload);
    }
    const bool done = course->move_servo(payload, open);
    if (done && open) {
        spent_.insert(payload);
    }
    if (drivers == Drivers::ANSWER) {
        answers_.emplace_back(course->time + SERVO_TIME, [respond, done] { respond(done); });
    }
}

void MissionTest::obey(const MotionSetpoint& msg) {
    if (lost_commands > 0) {
        --lost_commands;
        return;
    }
    if (killed_ || !armed_ || rejects || course->time < silent_until_) {
        rejected_id_ = msg.id;
        return;
    }
    MotionSetpoint in_course = msg;
    const Place target = mission_to_course({msg.position[0], msg.position[1], msg.position[5], msg.position[2]});
    in_course.position = {target.x, target.y, target.z, msg.position[3], msg.position[4], target.yaw};
    if (course->scenario.mirrored) {
        in_course.velocity[1] *= -1.0;
        in_course.velocity[5] *= -1.0;
    }
    course->hull.obey(in_course);
    const bool pushes = std::ranges::any_of(std::array{0, 1, 2, 5}, [&](const int axis) {
        return msg.mode[axis] == MotionSetpoint::POSITION || msg.velocity[axis] != 0.0 || msg.effort[axis] != 0.0;
    });
    let_go_ = lets_go_of_all(msg) || (let_go_ && !pushes);
}

void MissionTest::answer() {
    std::erase_if(answers_, [this](const auto& answer) {
        const bool due = answer.first <= course->time;
        if (due) {
            answer.second();
        }
        return due;
    });
}

void MissionTest::speak() {
    const rclcpp::Time now(time_ns_, RCL_ROS_TIME);
    if (ros_->mission) {
        rclcpp::Clock& clock = *ros_->mission->get_clock();
        const std::lock_guard<std::mutex> lock(clock.get_clock_mutex());
        (void)!rcl_set_ros_time_override(clock.get_clock_handle(), silent.contains("/clock") ? 0 : time_ns_);
    }
    const Hull& hull = course->hull;
    if (course->time >= silent_until_) {
        if (silent_until_ > 0.0) {
            silent_until_ = 0.0;
            reset_pose();
        }
        Error error = hull.control_error();
        const Place off = to_frame({0.0, 0.0, origin_.yaw}, {error.pos_error[0], error.pos_error[1]});
        const double side = course->scenario.mirrored ? -1.0 : 1.0;
        error.header.stamp = now;
        error.pos_error = {off.x, side * off.y, error.pos_error[2]};
        error.att_error[2] *= side;
        error.rejected_id = rejected_id_;
        if (!silent.contains("control/error")) {
            ros_->control_error->publish(error);
        }
        ControllerStatus control;
        control.killed = killed_;
        control.armed = armed_;
        control.failsafe = failsafe;
        control.let_go = let_go_;
        control.command_id = error.command_id;
        control.pose_resets = resets_;
        if (!silent.contains("control/status") && control != std::exchange(ros_->last_control_status, control)) {
            ros_->control_status->publish(control);
        }
    }
    nav_msgs::msg::Odometry odometry = hull.odometry();
    const Place at = course_to_mission(hull.estimate);
    odometry.header.stamp = now;
    odometry.pose.pose = make_prop("", at).pose.pose;
    odometry.twist.twist.linear.y *= course->scenario.mirrored ? -1.0 : 1.0;
    odometry.twist.twist.angular.z *= course->scenario.mirrored ? -1.0 : 1.0;
    if (!silent.contains("odometry/filtered")) {
        ros_->odometry->publish(odometry);
    }

    if (course->seen) {
        last_seen_ = props_said.value_or(*course->seen);
        PropArray msg;
        std::ranges::transform(last_seen_, std::back_inserter(msg.props),
                               [this](const Prop& prop) { return course_to_mission(prop); });
        ros_->vision->publish(msg);
    }
    if (ros_->mission) {
        if (time_ns_ % 1'000'000'000 == 0) {
            ros_->status_timer->execute_callback(std::make_shared<rcl_timer_call_info_t>());
        }
        ros_->executor.spin_some();
    }
}

// From the odom of the release to that of now, mirrored if the course is; mission_to_course() is the inverse.
Place MissionTest::course_to_mission(const Place& place) const {
    const Place now = to_frame(origin_, place);
    return course->scenario.mirrored ? Place{now.x, -now.y, -now.yaw, now.z} : now;
}

Place MissionTest::mission_to_course(const Place& place) const {
    return from_frame(origin_, course->scenario.mirrored ? Place{place.x, -place.y, -place.yaw, place.z} : place);
}

Prop MissionTest::course_to_mission(Prop prop) const {
    prop.pose.pose = make_prop("", course_to_mission(place_of(prop))).pose.pose;
    auto& covariance = prop.pose.covariance;
    const double c = std::cos(origin_.yaw), s = std::sin(origin_.yaw);
    const double xx = covariance[0], xy = covariance[1], yy = covariance[7];
    const double side = course->scenario.mirrored ? -1.0 : 1.0;
    covariance[0] = c * c * xx + 2.0 * c * s * xy + s * s * yy;
    covariance[7] = s * s * xx - 2.0 * c * s * xy + c * c * yy;
    covariance[1] = covariance[6] = side * (c * s * (yy - xx) + (c * c - s * s) * xy);
    if (course->scenario.mirrored) {
        for (auto& label : prop.labels) {
            label.key = label.key == "left_panel"    ? "right_panel"
                        : label.key == "right_panel" ? "left_panel"
                                                     : label.key;
        }
    }
    return prop;
}

bool MissionTest::is_broken() const {
    const ::testing::TestResult& result = *::testing::UnitTest::GetInstance()->current_test_info()->result();
    for (int i = failures_before_; i < result.total_part_count(); ++i) {
        if (result.GetTestPartResult(i).fatally_failed()) {
            return true;
        }
    }
    return false;
}

void MissionTest::check_command(const MotionSetpoint& msg) {
    ASSERT_FALSE(run_is_over_) << "it commands the vehicle of the next run";
    ASSERT_GT(msg.id, commands.empty() ? 0 : commands.back().id);
    ASSERT_EQ(msg.mode[0], msg.mode[1]) << "x and y go together";
    for (std::size_t axis = 0; axis < 6; ++axis) {
        ASSERT_TRUE(std::isfinite(msg.position[axis]) && std::isfinite(msg.velocity[axis])) << "axis " << axis;
        ASSERT_TRUE(msg.mode[axis] != MotionSetpoint::VELOCITY || (msg.timeout > 0.0 && msg.timeout <= 1.0));
    }
    ASSERT_TRUE(msg.speed >= 0.0 && msg.speed <= 1.0) << msg.speed;
    if (msg.mode[2] == MotionSetpoint::POSITION) {
        ASSERT_GE(msg.position[2], course->scenario.floor - 1e-9);
        ASSERT_TRUE(msg.surfacing || msg.position[2] <= course->scenario.ceiling + 1e-9) << msg.position[2];
    }
    surfacing_ = msg.mode[2] != MotionSetpoint::KEEP ? msg.surfacing : surfacing_;
    const double way = distance_between(mission_to_course({msg.position[0], msg.position[1]}), course->hull.estimate);
    ASSERT_FALSE(surfacing_ && msg.mode[0] == MotionSetpoint::POSITION && way > 0.5)
        << "it does not dive before it goes";
    if (msg.surfacing) {
        const auto octagon = std::ranges::find(last_seen_, "octagon", &Prop::name);
        const bool inside =
            octagon != last_seen_.end() && distance_between(place_of(*octagon), course->hull.estimate) < 1.1;
        ASSERT_TRUE(inside || status.task.empty()) << "it surfaces outside the octagon";
    }
}

void MissionTest::check_shot(const std::string& payload) {
    ASSERT_FALSE(run_is_over_) << payload << " is let go in the next run";
    ASSERT_FALSE(spent_.contains(payload)) << payload << " is let go twice";
    ASSERT_TRUE(payload.ends_with('0') || spent_.contains(payload.substr(0, payload.size() - 1) + "0"))
        << "one servo serves both, and passes the first on its way to the second";
    if (course->scenario.mission.starts_with('<')) {
        return;
    }
    const Hull& hull = course->hull;
    const auto tool = std::ranges::find(
        TOOLS, payload.starts_with("torpedo") ? payload + "_link" : "dropper_" + payload.substr(7) + "_link",
        [](const Tool& each) { return std::string(each.name); });
    const Place from = from_frame(hull.estimate, {tool->x, tool->y, 0.0, tool->z});
    const double half_board = game_number("props.torpedo_board.size") / 2.0;
    double off = NEVER;  // [m]
    for (const Prop& prop : last_seen_) {
        const Place at = to_frame(place_of(prop), from);
        if (payload.starts_with("marker") && prop.name.starts_with("bin_")) {
            off = std::min(off, std::hypot(at.x, at.y));
        } else if (payload.starts_with("torpedo") && prop.name.starts_with("torpedo_board") && at.x < 0.0) {
            const double y = at.y - at.x * std::tan(at.yaw);
            off = std::max({0.0, std::fabs(y) - half_board, std::fabs(at.z) - half_board});
        }
    }
    ASSERT_LT(off, payload.starts_with("marker") ? 0.35 : 0.05) << payload << " is let go beside everything";
    ASSERT_LT(std::hypot(hull.velocity.x, hull.velocity.y, hull.velocity.z), 0.1) << payload;
    ASSERT_LT(std::fabs(hull.velocity.yaw), 0.05) << payload;
}

void MissionTest::check_tick() {
    if (course->referee.breached && lost_in.empty() && !status.task.empty() && status.task != "octagon_last") {
        lost_in = status.task;
    }
    static const std::map<std::string, std::string> parts = {
        {"the gate's leg", "gate"}, {"the gate's divider", "gate"}, {"the board", "torpedo_board"}};
    const std::string& hit = course->hull.up_against;
    if (hit.empty() || std::fabs(course->hull.touched.at(hit) - 2.0) > DT / 2.0) {
        return;
    }
    const std::string name = parts.contains(hit) ? parts.at(hit) : hit;
    const auto prop = std::ranges::find(last_seen_, name, &Prop::name);
    if (prop != last_seen_.end() && prop->id != 0) {
        const double off = distance_between(course->hull.to_odom(course->props.at(name)), place_of(*prop));
        EXPECT_GT(off, 0.25) << "it is held by " << hit << ", which it knows, in " << status.task;
    }
}
