#pragma once

// The real MissionNode over a simulated course (course.hpp). The test plays everything around it: sub_control and the
// EKF, sub_vision, the drivers of the servos, and the crew. They share simulated time and take turns, a tick at a time,
// so a whole run takes about a second and is the same every time. Tests act and look only through topics, services and
// parameters, and at where the vehicle really is.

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

#include <sub_control_interfaces/msg/motion_setpoint.hpp>
#include <sub_control_interfaces/msg/pose_reset.hpp>
#include <sub_mission_interfaces/msg/mission_status.hpp>

#include "course.hpp"

// As the game file has them.
inline const std::vector<std::string> OBSTACLES = {
    "gate 1.475 0.09",      "gate 0.0 0.04",          "gate -1.475 0.09",   "slalom_* 1.524 0.02", "slalom_* 0.0 0.02",
    "slalom_* -1.524 0.02", "torpedo_board 0.0 0.46", "bin_* 0.0 0.24 0.0", "table 0.0 0.72 0.11",
};

using sub_mission_interfaces::msg::MissionStatus;
using sub_mission_interfaces::msg::TaskStatus;

// A case of a table goes by its name.
template <typename Case>
    requires requires(const Case &one) { one.name; }
void PrintTo(const Case &one, std::ostream *out) {
    *out << one.name;
}
constexpr auto NAME = [](const auto &info) { return std::string(info.param.name); };

class MissionTest : public ::testing::Test {
   public:
    static constexpr double DT = Hull::DT;  // s, a tick
    // The season's, which trees have as @gate_lane and so on.
    static std::map<std::string, double> sizes();

    MissionTest();
    ~MissionTest() override;
    void TearDown() override;
    // The nodes that a tree can have, as Groot2 has them in its projects.
    static std::string node_models();

    // --- A whole run

    // From the release until the mission has ended, or the time is up.
    const Referee &fly(const Scenario &scenario);
    // A tree of its own, given as its nodes: whether it succeeds. The vehicle starts 1 m deep.
    bool run(const std::string &tree, Scenario scenario = {});

    // --- Or step by step

    // The mission process is there, and waits for the release.
    void start(const Scenario &scenario);
    void release();
    // False once the mission has ended.
    bool tick();
    void pass(double seconds);
    bool until(const std::function<bool()> &done, double limit = 60.0);

    // --- What may happen meanwhile

    void kill();
    // Before the mission has seen that it was killed.
    void release_again();
    // odom begins anew where the vehicle is, as when the EKF restarts. `new_run`: as at a release.
    void reset_pose(bool new_run = false);
    // For so long nobody hears of sub_control, and the vehicle floats up. It comes back holding where it is.
    void lose_sub_control(double seconds);
    // The mission process dies, and later another one takes up its run.
    void crash();
    void replace();
    // sub_vision is another process from now on.
    void restart_vision();
    // SIGINT or SIGTERM.
    void interrupt();
    // Somebody else commands the vehicle, e.g. from a panel, and the mission may have `heard` that.
    void command(MotionSetpoint msg, bool heard = true);

    // --- What is so

    bool ended() const;
    std::uint8_t task(const std::string &name) const;  // a TaskStatus state
    bool warns(const std::string &words) const;
    // Whether the last command holds the vehicle, and level, or lets go of it.
    bool holds() const;
    bool lets_go() const;
    // Whether sub_control has let go of it.
    bool is_let_go() const { return let_go_; }

    std::unique_ptr<Course> course;
    MissionStatus status;                  // as last published
    std::vector<std::string> focus;        // what sub_vision is to look for
    std::vector<MotionSetpoint> commands;  // all since the release
    std::vector<std::string> servos;       // what they were asked: "open torpedo_0"
    std::string lost_in;                   // the task that a breach put an end to
    std::string story;                     // what has happened to the last run: a test that fails tells it

    // --- What the drivers and sub_vision do

    enum class Drivers { ANSWER, SAY_NOTHING, ARE_MISSING };
    Drivers drivers = Drivers::ANSWER;
    bool failsafe = false;                        // sub_control's
    bool rejects = false;                         // sub_control does, whatever it is asked for
    int lost_commands = 0;                        // how many more do not get to it
    std::set<std::string> silent;                 // topics on which nothing is said
    void say_again();                             // what is latched on them
    bool keeps_checkpoint = false;                // the mission, for one that replaces it: that takes a while
    std::optional<std::vector<Prop>> props_said;  // in place of what the cameras would show

   private:
    void note(const std::string &event);
    void hear();
    void say_killed();
    void launch(bool resume);
    void connect();
    void listen();
    void answer();
    void speak();
    void obey(const MotionSetpoint &msg);
    void ask(const std::string &payload, bool open, std::function<void(bool)> respond);
    void check_command(const MotionSetpoint &msg);
    void check_shot(const std::string &payload);
    void check_tick();
    // Whether something that always holds did not in this run, which is over then.
    bool is_broken() const;
    Place told(const Place &place) const;
    Place meant(const Place &place) const;
    Prop told(Prop prop) const;

    struct Ros;
    std::unique_ptr<Ros> ros_;
    std::int64_t time_ns_ = 100'000'000'000;
    std::vector<std::pair<double, std::function<void()>>> answers_;  // the drivers', and when, s of the run

    // sub_control's
    bool killed_ = true;
    bool armed_ = false;
    bool let_go_ = true;
    std::uint64_t rejected_id_ = 0;
    std::uint32_t resets_ = 0;
    std::optional<sub_control_interfaces::msg::PoseReset> last_reset_;
    double silent_until_ = 0.0;  // s
    Place origin_;               // odom's, in the odom of the release

    int failures_before_ = 0;      // of this test, in the runs before this one
    bool run_is_over_ = false;     // by a kill, or another run: nothing may be asked for any more
    bool surfacing_ = false;       // as it commanded last
    std::vector<Prop> last_seen_;  // as told last
    std::set<std::string> spent_;  // payload that was let go
};
