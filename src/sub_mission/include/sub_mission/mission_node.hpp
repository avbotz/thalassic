#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "behaviortree_cpp/bt_factory.h"
#include "behaviortree_cpp/loggers/groot2_publisher.h"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "sub_control_interfaces/msg/controller_status.hpp"
#include "sub_control_interfaces/msg/pose_reset.hpp"
#include "sub_driver_interfaces/srv/launch_torpedo.hpp"
#include "sub_driver_interfaces/srv/set_dropper.hpp"
#include "sub_driver_interfaces/srv/set_grabber.hpp"
#include "sub_mission/checkpoint.hpp"
#include "sub_mission/mission_clock.hpp"
#include "sub_mission/parameters.hpp"
#include "sub_mission/props.hpp"
#include "sub_mission/route.hpp"
#include "sub_mission/vehicle.hpp"
#include "sub_mission_interfaces/msg/mission_status.hpp"
#include "sub_vision_interfaces/msg/focus.hpp"
#include "sub_vision_interfaces/msg/prop_array.hpp"
#include "tf2/LinearMath/Transform.hpp"
#include "tf2/buffer_core.hpp"
#include "tf2_ros/transform_listener.hpp"

class MissionNode : public rclcpp::Node {
   public:
    using ControllerStatus = sub_control_interfaces::msg::ControllerStatus;
    using PoseReset = sub_control_interfaces::msg::PoseReset;
    using PropArray = sub_vision_interfaces::msg::PropArray;
    using StatusMsg = sub_mission_interfaces::msg::MissionStatus;
    using TaskMsg = sub_mission_interfaces::msg::TaskStatus;
    using LaunchTorpedo = sub_driver_interfaces::srv::LaunchTorpedo;
    using SetDropper = sub_driver_interfaces::srv::SetDropper;
    using SetGrabber = sub_driver_interfaces::srv::SetGrabber;

    MissionNode();

    // Loads the mission, waits for sub_control to begin a run, then runs it. False if the mission could not be loaded.
    bool run();
    bool load_mission();
    // Takes up the run in the file `checkpoint`. False if there is none to read.
    bool restore();
    // Waits until the vehicle is released, armed and its pose zeroed. False if interrupted before that.
    bool activate();
    void execute();
    // The parts of execute(). step() ticks the tree once, or waits while sub_control is gone with every deadline held.
    // False once the run is over.
    void begin();
    bool step();
    void finish();
    // After finish(), until it returns false: lets go of the vehicle again if sub_control has not taken that up.
    bool lettingGo();
    // Ends the run between ticks, stopping the vehicle. Async-signal-safe: mission.cpp's signal handler calls it.
    void interrupt() { interrupted = true; }

    // The C++ nodes trees can use.
    void registerNodes(BT::BehaviorTreeFactory &factory);
    // Entries every tree can read:
    //   @role               SURVEY or SEARCH: the parameter's, then that of the side of the gate passed
    //   @left_role          whose pictures hang on the gate's left, by leftRole(), set before every tick
    //   @panel_read         1 if that was read off it, set before every tick
    //   @side               +1 after the gate's left lane, -1 after its right
    //   @passed_unseen      1 while that is no more than what it was sent through, as nobody had seen the gate or
    //                       something kept it from there, and it may not have been through at all; 2 once it most
    //                       likely has, or no more can be done about it, but it is not clear which lane that was
    //   @rows               of the slalom passed
    //   @objects            in baskets
    //   @shut               1 while the gripper's jaws may be shut
    //   @surfaced           1 once it was up in the octagon
    //   @start_heading      parameter, nan if unknown
    //   @home_x _y _yaw     the start, then just past the gate, facing down the course
    //   @torpedo @marker    the next one to let go, 2 when both are gone or none can be
    //   @grabber            1 if there is one
    //   @filled             the crate with a marker in it
    //   @time_left          of the run, s, set before every tick
    //   @gate_lane ...      the season's measures, m (parameter sizes)
    void initBlackboard(BT::Blackboard &blackboard) const;

    void kill_callback(const std_msgs::msg::Bool &msg);
    // Another's command, from a panel or a terminal. One that lets go of the vehicle ends the run: whoever sent it
    // wants the propellers to stay off.
    void setpoint_callback(const Vehicle::SetpointMsg &msg);
    void status_callback(const ControllerStatus &msg);
    void reset_callback(const PoseReset &msg);
    void props_callback(PropSet &props, const PropArray &msg, const PropSet::Publisher &publisher = {});

    // A prop as sub_vision or else sub_acoustics has it; `min_seen` 0 takes one that is only on the course map.
    const Prop *prop(const std::string &name, unsigned min_seen = 0) const;
    // Whose pictures hang on the gate's left as seen from the start: as was read off it, or else as the crew said, or
    // as the course map has it. Empty if none does.
    std::string leftRole() const;
    // The names either has heard of.
    std::vector<std::string> prop_names() const;
    // What is known to stand in the water, and where moves got stuck, with `room` around it, and up to `doubt` more
    // where its place is uncertain, m.
    std::vector<Obstacle> obstacles(double room, double doubt) const;
    // A frame of the vehicle in base_link, e.g. dropper_0_link. Null, with the reason logged, if /tf_static has none.
    const tf2::Transform *tool(const std::string &name);

    double elapsed() const;  // s since the run started, pauses included
    double time_left() const { return parameters.run_time - elapsed(); }

    // A Task's record, added when it is first met.
    TaskRecord &task(const std::string &name);
    // Tells the world, and the checkpoint: when a task begins or ends, and every second.
    void report();
    // Marks payload as gone, e.g. torpedo_0.
    void use(const std::string &payload);
    // A driver was asked to let it go. It is marked as soon as `gone` says so, also if the node that asked was halted
    // or has given up by then: nothing is let go twice.
    void expect(const std::string &payload, std::function<std::optional<bool>()> gone);
    // Takes the answers that have come.
    void collect();
    // The props the models should look for: names, or prefixes ending in *.
    void focus(const std::vector<std::string> &props);

    MissionParameters parameters;
    bool check = false;      // parameter: main() only loads the mission, to see whether it does
    std::string checkpoint;  // parameter: file to keep `progress` in; none if empty
    bool resume = false;     // carrying on with the run in it (parameter resume)

    // Callbacks run on the executor thread and execute() ticks the tree on another, so the state below is only touched
    // under state_mutex, which each tick holds. So nothing in a tick may wait for a callback.
    Vehicle vehicle;
    PropSet vision, acoustics;
    // Where moves got stuck.
    std::vector<Point> bumps;
    // The way it has come in this run, as odom had it at the time.
    std::vector<Point> way;
    static constexpr double WAY_STEP = 0.1;
    double way_step = WAY_STEP;  // m between two points of it
    std::map<std::string, tf2::Transform> tools;
    Checkpoint progress;
    std::uint8_t state = StatusMsg::WAITING;
    std::vector<std::string> focused;
    bool killed = true;
    bool let_go = false;  // by somebody else, during this run
    // sub_control has moved the vehicle for a command of this run, also of the process before this one: so that it is
    // let go is not only how the run began.
    bool followed = false;
    // sub_control's, from one message, as only together they say whether this is still the same run.
    bool armed = false;
    bool failsafe = false;     // it has cut the thrusters: no state estimate, or no IMU
    std::uint32_t resets = 0;  // of the pose, so far

    rclcpp::Client<LaunchTorpedo>::SharedPtr launch_torpedo;
    rclcpp::Client<SetDropper>::SharedPtr set_dropper;
    rclcpp::Client<SetGrabber>::SharedPtr set_grabber;

   private:
    // What the mission cannot run without right now, or nothing.
    std::string missing() const;
    // Whether there was a pose reset that has not arrived. It may have begun another run.
    bool reset_to_come() const { return resets > progress.resets; }
    std::vector<std::string> warnings() const;
    void refresh_blackboard();
    void publish_status();
    void save_progress();

    mutable std::mutex state_mutex;
    // The last pose reset.
    std::optional<rclcpp::Time> zeroed;
    // The rebased pose's props are not to be told from the old ones, so none are taken for a moment.
    MissionClock::time_point rebased = MissionClock::time_point::min();
    // What the run, or its beginning, waits for.
    std::string paused;
    // Payload and whether it is gone, once its driver has said so.
    std::vector<std::pair<std::string, std::function<std::optional<bool>()>>> expected;
    MissionClock::time_point began;
    std::atomic<bool> interrupted{false};

    tf2::BufferCore tf_buffer;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener;
    std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions;
    rclcpp::Publisher<StatusMsg>::SharedPtr status_publisher;
    rclcpp::Publisher<sub_vision_interfaces::msg::Focus>::SharedPtr focus_publisher;
    rclcpp::TimerBase::SharedPtr status_timer;

    // Null if groot_port is 0 or taken. Before `tree`, so it still sees the halt ~Tree does.
    std::unique_ptr<BT::Groot2Publisher> groot_publisher;
    std::unique_ptr<BT::StatusChangeLogger> status_logger;

   public:
    // Last, so it is destroyed first: ~Tree halts running nodes, which use the members above.
    std::optional<BT::Tree> tree;
};
