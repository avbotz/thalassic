#pragma once

// The real MissionNode over a simulated course; the test plays sub_control, the EKF, sub_vision and the crew.
// All take turns, a tick at a time in simulated time, so that every run is the same.

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/parameter.hpp>
#include <sub_control_interfaces/msg/motion_setpoint.hpp>
#include <sub_control_interfaces/msg/pose_reset.hpp>
#include <sub_mission_interfaces/msg/mission_status.hpp>

#include "course.hpp"

inline const std::vector<std::string> OBSTACLES = {
    "gate 1.475 0.09",      "gate 0.0 0.04",          "gate -1.475 0.09",   "slalom_* 1.524 0.02", "slalom_* 0.0 0.02",
    "slalom_* -1.524 0.02", "torpedo_board 0.0 0.46", "bin_* 0.0 0.24 0.0", "table 0.0 0.72 0.11",
};

using sub_mission_interfaces::msg::MissionStatus;
using sub_mission_interfaces::msg::TaskStatus;

template <typename Case>
    requires requires(const Case& one) { one.name; }
void PrintTo(const Case& one, std::ostream* out) {
    *out << one.name;
}
constexpr auto NAME = [](const auto& info) { return std::string(info.param.name); };

class MissionTest : public ::testing::Test {
   public:
    static constexpr double DT = Hull::DT;  // s, a tick
    static std::map<std::string, double> sizes();

    MissionTest();
    ~MissionTest() override;
    void TearDown() override;
    static std::string node_models();

    const Referee& fly(const Scenario& scenario);
    // `tree` is its nodes; true if it succeeds. The vehicle starts 1 m deep.
    bool run(const std::string& tree, Scenario scenario = {});

    void start(const Scenario& scenario);
    void release();
    bool tick();
    void pass(double seconds);
    bool until(const std::function<bool()>& done, double limit = 60.0);

    void kill();
    void reset_pose(bool new_run = false);
    // The vehicle floats up, and sub_control comes back holding where it is.
    void lose_sub_control(double seconds);
    void crash();
    void replace();
    void restart_vision();
    void interrupt();
    // If not `heard`, only sub_control gets it.
    void command(MotionSetpoint msg, bool heard = true);
    rcl_interfaces::msg::SetParametersResult set(const std::vector<rclcpp::Parameter>& parameters);
    rclcpp::Parameter parameter(const std::string& name) const;

    bool ended() const { return ended_; }
    std::uint8_t task(const std::string& name) const;
    bool warns(const std::string& words) const;
    bool holds() const;
    bool lets_go() const;
    bool is_let_go() const { return let_go_; }

    std::unique_ptr<Course> course;
    MissionStatus status;
    MissionStatus waiting_status;
    std::vector<std::string> focus;
    std::vector<MotionSetpoint> commands;
    std::vector<std::string> servos;
    std::string lost_in;
    std::string story;

    enum class Drivers { ANSWER, SAY_NOTHING, ARE_MISSING };
    Drivers drivers = Drivers::ANSWER;
    bool failsafe = false;
    bool rejects = false;
    int lost_commands = 0;
    std::set<std::string> silent;
    void say_again();
    std::optional<std::vector<Prop>> props_said;

   private:
    void note(const std::string& event);
    void hear();
    void say_killed();
    void launch();
    void end_process();
    void connect();
    void listen();
    void answer();
    void speak();
    void obey(const MotionSetpoint& msg);
    void ask(const std::string& payload, bool open, std::function<void(bool)> respond);
    void check_command(const MotionSetpoint& msg);
    void check_shot(const std::string& payload);
    void check_tick();
    bool is_broken() const;
    Place course_to_mission(const Place& place) const;
    Place mission_to_course(const Place& place) const;
    Prop course_to_mission(Prop prop) const;

    struct Ros;
    std::unique_ptr<Ros> ros_;
    std::int64_t time_ns_ = 100'000'000'000;
    std::vector<std::pair<double, std::function<void()>>> answers_;

    bool killed_ = true;
    bool armed_ = false;
    bool let_go_ = true;
    std::uint64_t rejected_id_ = 0;
    std::uint32_t resets_ = 0;
    std::optional<sub_control_interfaces::msg::PoseReset> last_reset_;
    double silent_until_ = 0.0;  // [s]
    Place origin_;

    int failures_before_ = 0;
    bool run_is_over_ = false;
    bool ended_ = false;
    double run_time_ = 0.0;  // [s]
    bool surfacing_ = false;
    std::vector<Prop> last_seen_;
    std::set<std::string> spent_;
};
