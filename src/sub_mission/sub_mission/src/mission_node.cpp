#include "sub_mission/mission_node.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <format>
#include <stdexcept>
#include <utility>

#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

using namespace std::chrono_literals;

namespace sub_mission {

namespace {

using sub_mission_interfaces::msg::TaskStatus;

constexpr auto TICK = 50ms;
constexpr auto PROPS_FRESH = 2s;
constexpr auto REBASE_SETTLE = 1s;
constexpr auto TAKEOVER_PROPS = 2s;
constexpr auto LET_GO_WAIT = 10s;
constexpr const char* RELEASE = "the kill switch release";

// The launch that respawns this process finds it again, another launch does not.
std::filesystem::path checkpoint_in(const std::filesystem::path& directory, std::string space) {
    std::ranges::replace(space, '/', '_');
    return directory / std::format("sub_mission_{}{}.json", getppid(), space);
}

const char* to_string(const std::uint8_t task_state) {
    switch (task_state) {
        case TaskStatus::SUCCEEDED:
            return "succeeded";
        case TaskStatus::FAILED:
            return "failed";
        case TaskStatus::TIMED_OUT:
            return "timed out";
        case TaskStatus::SKIPPED:
            return "skipped";
        default:
            return "not finished";
    }
}

bool lets_go(const Vehicle::SetpointMsg& msg) {
    return std::ranges::all_of(msg.mode, [](auto mode) { return mode == Vehicle::SetpointMsg::EFFORT; }) &&
           std::ranges::all_of(msg.effort, [](double effort) { return effort == 0.0; });
}

bool is_finite(const Prop& prop) {
    const Pose pose = origin(prop);
    return std::isfinite(pose[X] + pose[Y] + pose[Z] + pose[YAW]);
}

Prop in_run(Prop prop, const Vehicle& vehicle) {
    const Pose pose = vehicle.in_run(origin(prop));
    const tf2::Vector3 up(0.0, 0.0, 1.0);
    prop.pose.covariance =
        tf2::transformCovariance(prop.pose.covariance, tf2::Transform(tf2::Quaternion(up, vehicle.odom()[2])));
    prop.pose.pose.position.x = pose[X];
    prop.pose.pose.position.y = pose[Y];
    prop.pose.pose.orientation = tf2::toMsg(tf2::Quaternion(up, pose[YAW]));
    return prop;
}

}

MissionNode::MissionNode(const std::filesystem::path& directory)
    : rclcpp::Node("sub_mission"), checkpoint_file_(checkpoint_in(directory, get_namespace())), mission_(*this) {
    const auto clock =
        get_parameter("use_sim_time").as_bool() ? get_clock() : std::make_shared<rclcpp::Clock>(RCL_STEADY_TIME);
    MissionClock::follow(clock);
    process_began_ = MissionClock::unpaused();
    mission_.report = [this] { report_and_save(); };

    checkpoint_.next.declare(*this);
    take_over_checkpoint();
    checkpoint_.next.validate();
    if (!checkpoint_.next.mission.empty()) {
        MissionTree(checkpoint_.next, mission_);
    }
    on_parameters_ = add_on_set_parameters_callback(
        [this](const std::vector<rclcpp::Parameter>& changes) { return on_parameters(changes); });

    subscribe();
    status_publisher_ = create_publisher<MissionStatus>("mission/status", rclcpp::QoS(1).transient_local());
    status_timer_ = create_wall_timer(1s, [this] { report_and_save(); });
    tick_timer_ = rclcpp::create_timer(this, clock, TICK, [this] { tick(); });
    announce();
}

MissionNode::~MissionNode() {
    mission_.report = [] {};  // a tree that is still running reports its end
}

void MissionNode::subscribe() {
    const auto latched = rclcpp::QoS(10).transient_local();
    subscriptions_ = {
        create_subscription<std_msgs::msg::Bool>("kill_switch", latched,
                                                 [this](const std_msgs::msg::Bool& msg) { on_kill_switch(msg.data); }),
        create_subscription<Vehicle::SetpointMsg>(
            "motion_setpoint", 10,
            [this](const Vehicle::SetpointMsg& msg, const rclcpp::MessageInfo& info) {
                if (!mission_.vehicle.is_own_command(info)) {
                    on_setpoint_from_elsewhere(msg);
                }
            }),
        create_subscription<PoseReset>("control/pose_reset", latched,
                                       [this](const PoseReset& msg) { on_pose_reset(msg); }),
        create_subscription<ControllerStatus>("control/status", 1,
                                              [this](const ControllerStatus& msg) { on_control_status(msg); }),
        create_subscription<Vehicle::ErrorMsg>(
            "control/error", 10, [this](const Vehicle::ErrorMsg& msg) { mission_.vehicle.on_error(msg); }),
        create_subscription<nav_msgs::msg::Odometry>(
            "odometry/filtered", 10, [this](const nav_msgs::msg::Odometry& msg) { mission_.vehicle.on_odometry(msg); }),
        create_subscription<PropArray>("vision/props", 10,
                                       [this](const PropArray& msg, const rclcpp::MessageInfo& info) {
                                           on_props(msg, std::to_array(info.get_rmw_message_info().publisher_gid.data));
                                       }),
    };
}

void MissionNode::on_kill_switch(const bool killed) {
    if (killed != std::exchange(killed_, killed)) {
        RCLCPP_WARN(get_logger(), "Kill switch %s.", killed ? "engaged" : "released");
    }
    if (!killed) {
        return;
    }
    pending_release_.reset();
    abandon();
    if (std::exchange(checkpoint_.run, std::nullopt)) {
        RCLCPP_INFO(get_logger(), "The run of the one that died is over: waiting for the next release.");
        save();
    }
}

rcl_interfaces::msg::SetParametersResult MissionNode::on_parameters(const std::vector<rclcpp::Parameter>& changes) {
    rcl_interfaces::msg::SetParametersResult result;
    result.successful = true;
    MissionParameters changed = checkpoint_.next;
    if (std::ranges::count_if(changes, [&](const rclcpp::Parameter& change) { return changed.take(change); }) == 0) {
        return result;
    }
    try {
        changed.validate();
        if (!changed.mission.empty() && changed.mission != checkpoint_.next.mission) {
            MissionTree(changed, mission_);
        }
        checkpoint_.next = changed;
        announce();
        save();
    } catch (const std::exception& error) {
        result.successful = false;
        result.reason = std::format("mission '{}': {}", changed.mission, error.what());
        RCLCPP_ERROR(get_logger(), "%s. The next release still runs '%s' as %s.", result.reason.c_str(),
                     checkpoint_.next.mission.c_str(), checkpoint_.next.role.c_str());
    }
    return result;
}

void MissionNode::announce() {
    if (checkpoint_.next.mission.empty()) {
        RCLCPP_INFO(get_logger(), "No mission is chosen: a release does nothing.");
    } else {
        RCLCPP_INFO(get_logger(), "The next release runs '%s' as %s.", checkpoint_.next.mission.c_str(),
                    checkpoint_.next.role.c_str());
    }
    if (phase_ == Phase::WAITING) {
        publish_status(MissionStatus::WAITING);
    }
}

void MissionNode::on_setpoint_from_elsewhere(const Vehicle::SetpointMsg& msg) {
    let_go_by_others_ = let_go_by_others_ || (lets_go(msg) && phase_ == Phase::RUNNING);
}

void MissionNode::on_control_status(const ControllerStatus& msg) {
    armed_ = msg.armed;
    failsafe_ = msg.failsafe;
    resets_announced_ = msg.pose_resets;
    if (!armed_ || is_reset_to_come()) {
        has_moved_vehicle_ = false;
    } else if (phase_ == Phase::RUNNING && mission_.vehicle.is_last(msg.command_id) && !msg.let_go &&
               !std::exchange(has_moved_vehicle_, true)) {
        save();
    }
    // Only sub_control may have heard a command to let go: resending ours would restart the propellers.
    let_go_by_others_ =
        let_go_by_others_ || (checkpoint_.run && has_moved_vehicle_ && msg.let_go && !mission_.vehicle.is_limp());
}

void MissionNode::on_pose_reset(const PoseReset& msg) {
    const std::int64_t stamp = rclcpp::Time(msg.header.stamp).nanoseconds();
    const bool is_known = msg.new_run ? stamp == checkpoint_.release : msg.count == resets_heard_;
    resets_heard_ = msg.count;
    zeroed_ = msg.header.stamp;
    if (msg.new_run && !is_known) {
        on_release(stamp);
        return;
    }
    if (!checkpoint_.run) {
        return;
    }
    if (phase_ == Phase::WAITING) {
        pending_release_ = checkpoint_.release;
    }
    if (!is_known) {
        RCLCPP_WARN(get_logger(),
                    "The pose was re-zeroed during the run, at (%.2f, %.2f), %.2f rad: carrying on from there.", msg.x,
                    msg.y, msg.yaw);
        mission_.vehicle.rebase(msg.x, msg.y, msg.yaw);
        rebased_ = MissionClock::unpaused();
        save();
    }
}

void MissionNode::on_release(const std::int64_t stamp) {
    abandon();
    checkpoint_.run.reset();
    mission_.forget_last_run();
    has_moved_vehicle_ = let_go_by_others_ = false;
    if (checkpoint_.next.mission.empty()) {
        RCLCPP_WARN(get_logger(), "Released, but no mission is chosen: nothing runs.");
        pending_release_.reset();
        checkpoint_.release = stamp;
        save();
    } else {
        pending_release_ = stamp;
    }
}

void MissionNode::on_props(const PropArray& msg, const PropSet::Publisher& publisher) {
    if (rebased_ && MissionClock::unpaused() - *rebased_ < REBASE_SETTLE) {
        return;
    }
    std::vector<Prop> props;
    for (const Prop& prop : msg.props) {
        if (is_finite(prop)) {
            props.push_back(in_run(prop, mission_.vehicle));
        }
    }
    mission_.surroundings.update_props(props, publisher);
}

void MissionNode::take_over_checkpoint() {
    const std::optional<Checkpoint> left = Checkpoint::load(checkpoint_file_);
    if (!left) {
        return;
    }
    RCLCPP_WARN(get_logger(), "Started in place of one that died, with the parameters that were set in it.");
    checkpoint_ = *left;
    set_parameters_atomically(checkpoint_.next.as_ros());
    if (!checkpoint_.run) {
        return;
    }
    RunRecord& run = *checkpoint_.run;
    if (++run.crashes > MAX_TAKEOVERS) {
        RCLCPP_ERROR(get_logger(), "The mission died %d times: giving up until the next release.", run.crashes);
        checkpoint_.run.reset();
    } else {
        RCLCPP_WARN(get_logger(), "Taking up the run (%d of %d).", run.crashes, MAX_TAKEOVERS);
        mission_.take_over(run);
        resets_heard_ = run.pose_resets;
        has_moved_vehicle_ = run.has_moved_vehicle;
    }
    save();
}

void MissionNode::tick() {
    if (phase_ == Phase::WAITING && missing_to_control().empty() && missing_to_begin().empty()) {
        begin();
    }
    if (phase_ == Phase::RUNNING) {
        carry_on();
    } else if (phase_ == Phase::LETTING_GO) {
        insist_on_letting_go();
    }
}

std::string MissionNode::missing_to_control() const {
    if (killed_) {
        return RELEASE;
    }
    if (!armed_) {
        return "sub_control to arm (control/status)";
    }
    if (is_reset_to_come()) {
        return "the last pose reset (control/pose_reset)";
    }
    if (failsafe_) {
        return "sub_control's failsafe to end (no state estimate or IMU)";
    }
    return mission_.vehicle.is_controlled() ? "" : "sub_control (control/error)";
}

std::string MissionNode::missing_to_begin() const {
    if (!pending_release_) {
        return RELEASE;
    }
    if (now().nanoseconds() == 0) {
        return "the simulator's time (/clock)";
    }
    if (!mission_.vehicle.is_connected()) {
        return "sub_control to listen (motion_setpoint)";
    }
    if (mission_.vehicle.odometry_stamp() < zeroed_) {
        return "the zeroed pose (odometry/filtered)";
    }
    if (checkpoint_.run && !mission_.surroundings.props_heard() &&
        MissionClock::unpaused() - process_began_ < TAKEOVER_PROPS) {
        return "sub_vision (vision/props)";
    }
    return "";
}

void MissionNode::begin() {
    checkpoint_.release = *std::exchange(pending_release_, std::nullopt);
    const bool taken_over = checkpoint_.run.has_value();
    if (!taken_over) {
        checkpoint_.run.emplace();
        checkpoint_.run->started = now().nanoseconds();
        checkpoint_.run->parameters = checkpoint_.next;
    }
    const RunRecord run = *checkpoint_.run;
    mission_.begin(run.parameters,
                   MissionClock::unpaused() - MissionClock::duration(now().nanoseconds() - run.started));
    try {
        tree_.reset();  // Groot2's port has to be free for the next
        tree_.emplace(run.parameters, mission_);
    } catch (const std::exception& error) {
        RCLCPP_ERROR(get_logger(), "Mission '%s' does not load, nothing runs: %s", run.parameters.mission.c_str(),
                     error.what());
        checkpoint_.run.reset();
        save();
        return;
    }
    if (run.parameters.groot_port != 0) {
        tree_->publish_to_groot(static_cast<unsigned>(run.parameters.groot_port));
    }
    tree_->restore_blackboard(run.blackboard);
    phase_ = Phase::RUNNING;
    RCLCPP_INFO(get_logger(), "%s mission '%s' as %s with %.0f s left.", taken_over ? "Carrying on with" : "Executing",
                run.parameters.mission.c_str(), run.parameters.role.c_str(), mission_.time_left());
    report_and_save();
}

void MissionNode::carry_on() {
    if (let_go_by_others_) {
        RCLCPP_WARN(get_logger(), "Somebody let go of the vehicle: the run is over.");
        end(MissionStatus::STOPPED);
        return;
    }
    if (const std::string waiting = missing_to_control(); !waiting.empty()) {
        pause(waiting);
        return;
    }
    resume();
    if (mission_.vehicle.is_unanswered()) {
        RCLCPP_WARN(get_logger(), "sub_control has not taken up the last command: sending the targets again.");
        mission_.vehicle.resend();
    }
    mission_.collect_answers();
    mission_.surroundings.add_to_way(mission_.vehicle.place());
    std::uint8_t outcome = MissionStatus::FAILED;
    try {
        const BT::NodeStatus status = tree_->tick();
        if (status == BT::NodeStatus::RUNNING) {
            return;
        }
        RCLCPP_INFO(get_logger(), "The mission finished with %s.", BT::toStr(status).c_str());
        outcome = status == BT::NodeStatus::SUCCESS ? MissionStatus::SUCCEEDED : MissionStatus::FAILED;
    } catch (const std::exception& error) {
        RCLCPP_ERROR(get_logger(), "The mission threw: %s", error.what());
    }
    end(outcome);
}

void MissionNode::pause(const std::string& waiting) {
    if (paused_for_ != waiting) {
        RCLCPP_WARN(get_logger(), "Paused: waiting for %s.", waiting.c_str());
        paused_for_ = waiting;
        MissionClock::pause();
    }
}

void MissionNode::resume() {
    if (!paused_for_.empty()) {
        RCLCPP_INFO(get_logger(), "Carrying on.");
        paused_for_.clear();
        MissionClock::resume();
        mission_.vehicle.resend();
    }
}

void MissionNode::end(const std::uint8_t state) {
    Vehicle& vehicle = mission_.vehicle;
    if (is_reset_to_come()) {
        vehicle.fall_silent();
    }
    tree_->halt();
    paused_for_.clear();
    MissionClock::resume();
    for (const TaskRecord& task : mission_.tasks.records()) {
        RCLCPP_INFO(get_logger(), "  %-16s %-12s %5.0f s", task.name.c_str(), to_string(task.state), task.duration);
    }
    // The officials' clock stops while the vehicle is fetched, and in practice starts anew.
    RCLCPP_INFO(get_logger(), "The run took %.0f of %.0f s: for another one in the same slot, set run_time.",
                mission_.elapsed(), mission_.parameters().run_time);
    if (vehicle.is_surfacing() || let_go_by_others_) {
        vehicle.go_limp();
    } else {
        vehicle.hold(ALL_AXES);
    }
    publish_status(state);
    checkpoint_.run.reset();
    save();
    let_go_since_ = MissionClock::unpaused();
    phase_ = vehicle.is_limp() ? Phase::LETTING_GO : Phase::WAITING;
}

void MissionNode::abandon() {
    // Or this run's commands could start the next one's propellers.
    mission_.vehicle.fall_silent();
    if (phase_ == Phase::RUNNING) {
        end(MissionStatus::STOPPED);
    }
    phase_ = Phase::WAITING;
}

void MissionNode::insist_on_letting_go() {
    if (mission_.vehicle.is_answered()) {
        phase_ = Phase::WAITING;
    } else if (MissionClock::unpaused() - let_go_since_ > LET_GO_WAIT) {
        RCLCPP_ERROR(get_logger(), "sub_control does not say that it let go of the vehicle: kill it first.");
        phase_ = Phase::WAITING;
    } else if (mission_.vehicle.is_unanswered() && !is_reset_to_come()) {
        mission_.vehicle.resend();
    }
}

void MissionNode::shut_down() {
    if (phase_ == Phase::RUNNING) {
        RCLCPP_WARN(get_logger(), "The mission is interrupted.");
        end(MissionStatus::STOPPED);
    }
    mission_.vehicle.flush();
    std::filesystem::remove(checkpoint_file_);
}

void MissionNode::report_and_save() {
    if (phase_ == Phase::RUNNING) {
        tree_->refresh_blackboard();
        save();
    }
    publish_status(phase_ == Phase::RUNNING ? MissionStatus::RUNNING : MissionStatus::WAITING);
}

void MissionNode::publish_status(const std::uint8_t state) {
    MissionStatus msg;
    msg.header.stamp = now();
    msg.state = state;
    msg.warnings = warnings();
    if (state == MissionStatus::WAITING) {
        const MissionParameters& next = checkpoint_.run ? checkpoint_.run->parameters : checkpoint_.next;
        msg.mission = next.mission;
        msg.role = next.role;
        msg.start_heading = static_cast<float>(next.start_heading);
        msg.time_left = static_cast<float>(next.run_time);
    } else {
        msg.mission = mission_.parameters().mission;
        msg.role = tree_->role();
        msg.start_heading = static_cast<float>(mission_.parameters().start_heading);
        msg.elapsed = static_cast<float>(mission_.elapsed());
        msg.time_left = static_cast<float>(mission_.time_left());
        for (const TaskRecord& record : mission_.tasks.records()) {
            TaskStatus task;
            task.name = record.name;
            task.state = record.state;
            task.duration = static_cast<float>(record.duration);
            msg.tasks.push_back(task);
        }
        const TaskRecord* running = mission_.tasks.running();
        msg.task = running != nullptr ? running->name : "";
    }
    status_publisher_->publish(msg);
}

std::vector<std::string> MissionNode::warnings() const {
    if (phase_ == Phase::LETTING_GO) {
        return {"waiting for sub_control to let go of the vehicle"};
    }
    if (phase_ == Phase::WAITING) {
        if (checkpoint_.next.mission.empty() && !checkpoint_.run) {
            return {"no mission is chosen: a release does nothing"};
        }
        const std::string waiting = missing_to_control();
        return {"waiting for " + (waiting.empty() ? missing_to_begin() : waiting)};
    }
    std::vector<std::string> warnings;
    if (!paused_for_.empty()) {
        warnings.push_back("paused, waiting for " + paused_for_);
    }
    if (const auto& heard = mission_.surroundings.props_heard(); !heard) {
        warnings.emplace_back("no vision/props yet");
    } else if (const auto age = MissionClock::unpaused() - *heard; age > PROPS_FRESH) {
        warnings.push_back(std::format("vision/props silent for {:.0f} s", to_seconds(age)));
    }
    if (!mission_.vehicle.measures(HORIZONTAL)) {
        warnings.emplace_back("x and y are not measured (no DVL)");
    }
    return warnings;
}

void MissionNode::save() {
    if (checkpoint_.run) {
        RunRecord& run = *checkpoint_.run;
        mission_.write_down(run);
        run.pose_resets = resets_heard_;
        run.has_moved_vehicle = has_moved_vehicle_ && !mission_.vehicle.is_limp();
        if (phase_ == Phase::RUNNING) {
            run.blackboard = tree_->blackboard();
        }
    }
    try {
        checkpoint_.save(checkpoint_file_);
    } catch (const std::exception& error) {
        RCLCPP_WARN(get_logger(), "Should this process die, the next one will not know this: %s.", error.what());
    }
}

}
