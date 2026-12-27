// What keeps the thrusters off, what stops them, and what must not start them again. Pool::check_laws() watches over
// all of it in every cycle; here is what sub_control does about it.

#include "pool.hpp"

#include <format>
#include <limits>
#include <random>

// --- Before it arms

struct Obstacle {
    const char* name;
    void (*cause)(Pool&);
    void (*mend)(Pool&);
    const char* says;
    friend void PrintTo(const Obstacle& obstacle, std::ostream* out) { *out << obstacle.name; }
};

class Obstacles : public Pool, public ::testing::WithParamInterface<Obstacle> {};

INSTANTIATE_TEST_SUITE_P(All, Obstacles,
                         ::testing::Values(Obstacle{"NoOdometry", [](Pool& p) { p.sensors.ekf = false; },
                                                    [](Pool& p) { p.sensors.ekf = true; }, "state estimate"},
                                           Obstacle{"NoImu", [](Pool& p) { p.sensors.imu = false; },
                                                    [](Pool& p) { p.sensors.imu = true; }, "IMU"},
                                           Obstacle{"NoDepth", [](Pool& p) { p.sensors.depth = false; },
                                                    [](Pool& p) { p.sensors.depth = true; }, "depth"},
                                           Obstacle{"UnsureOfItsDepth", [](Pool& p) { p.unsure_of_depth = true; },
                                                    [](Pool& p) { p.unsure_of_depth = false; }, "depth"},
                                           // A stack that is started with the switch out must not drive off.
                                           Obstacle{"ReleasedBeforeItStarted",
                                                    [](Pool& p) {
                                                        p.stop_node();
                                                        p.kill(false);
                                                        p.start_node();
                                                    },
                                                    [](Pool& p) { p.kill(true); }, "kill switch"}),
                         [](const auto& info) { return info.param.name; });

TEST_P(Obstacles, KeepItFromArmingAndItSaysSoAndArmsOnceTheyAreGone) {
    hull.state.position.z() = -1.0;
    fly(1.0);
    GetParam().cause(*this);
    fly(3.0);
    kill(false);
    EXPECT_TRUE(still(3.0));
    EXPECT_FALSE(armed);
    EXPECT_TRUE(says("arming", "released but not armed") && says("arming", GetParam().says)) << diagnostics["arming"];
    go({0.0, 0.0, -1.0, 0.0});
    EXPECT_TRUE(status.command_rejected);

    GetParam().mend(*this);
    fly(0.5);
    kill(false);
    EXPECT_TRUE(until([this] { return armed; }, 3.0));
    EXPECT_TRUE(still(2.0)) << "it moves without having been told to";
    go({0.0, 0.0, -1.0, 0.0});
    EXPECT_TRUE(until([this] { return pushing(); }, 1.0));
}

// --- In flight

TEST_F(Pool, AKillStopsItInWhateverItDoesAndEndsTheRun) {
    const std::vector<std::function<void()>> doing = {
        [] {},  // holding its place
        [this] {
            go({4.0, 0.0, -1.5, 0.0});
            fly(3.0);
        },  // on its way
        [this] {
            go({0.0, 0.0, -1.0, 3.0});
            fly(1.0);
        },                                              // turning
        [this] { EXPECT_TRUE(ask_for_pose_reset()); },  // its frame is being moved
        [this] {
            sensors.imu = false;
            fly(2.0);
        },  // in the failsafe
    };
    for (std::size_t k = 0; k < doing.size(); ++k) {
        SCOPED_TRACE(k);
        sensors = {};
        ASSERT_NO_FATAL_FAILURE(release_at_depth(1.0));
        doing[k]();
        kill(true);
        cycle();
        EXPECT_FALSE(pushing()) << "after a cycle";
        EXPECT_FALSE(armed);
        sensors = {};
        fly(2.0);
        // It has drifted, and is let go again: that is the new origin, and the old run's target is forgotten.
        const std::size_t before = resets.size();
        kill(false);
        ASSERT_TRUE(until([&] { return resets.size() > before; }));
        EXPECT_TRUE(resets.back().new_run);
        EXPECT_TRUE(status.let_go);
        EXPECT_TRUE(still(3.0));
        EXPECT_LT(std::hypot(place().x, place().y), 0.3);
    }
}

struct Loss {
    const char* name;
    void (*sensors)(Pool&);
    double stops_after;  // [s], or infinity: it does not
    const char* says;
    friend void PrintTo(const Loss& loss, std::ostream* out) { *out << loss.name; }
};

class Losses : public Pool, public ::testing::WithParamInterface<Loss> {};

constexpr double NEVER = std::numeric_limits<double>::infinity();

INSTANTIATE_TEST_SUITE_P(
    All, Losses,
    ::testing::Values(Loss{"Odometry", [](Pool& p) { p.sensors.ekf = false; }, 0.5, "state estimate"},
                      Loss{"Imu", [](Pool& p) { p.sensors.imu = false; }, 1.0, "IMU"},
                      Loss{"Depth", [](Pool& p) { p.sensors.depth = false; }, NEVER, "no depth"},
                      Loss{"Dvl", [](Pool& p) { p.sensors.dvl = false; }, NEVER, "dead reckoning"}),
    [](const auto& info) { return info.param.name; });

TEST_P(Losses, StopItOnlyIfItCannotDoWithoutAndItGoesOnOnceTheyAreBack) {
    const Loss& loss = GetParam();
    release_at_depth(1.5);
    const Target target{2.0, 0.0, -1.5, 0.5};
    go(target);
    fly(2.0);
    ASSERT_TRUE(pushing());
    loss.sensors(*this);
    if (loss.stops_after < NEVER) {
        fly(loss.stops_after - 0.1);
        EXPECT_TRUE(pushing()) << "it gives up too soon";
        fly(0.2);
        EXPECT_TRUE(status.failsafe);
        const double depth = hull.state.position.z();
        EXPECT_TRUE(still(4.0));
        EXPECT_GT(hull.state.position.z(), depth + 0.1) << "it does not float up";
    } else {
        EXPECT_LT(most(12.0, [&] { return std::fabs(hull.state.position.z() - target.z); }), 0.1);
        EXPECT_TRUE(pushing());
        EXPECT_GT(place().x, 1.0) << "it does not go on";
    }
    EXPECT_TRUE(says("sensors", loss.says)) << diagnostics["sensors"];
    sensors = {};
    fly(20.0);
    EXPECT_LT(distance(target), 0.05 + drift());  // which a DVL that is back cannot take away
    EXPECT_LT(drift(), 1.0);
    EXPECT_EQ(diagnostics["sensors"], "all fresh");
}

TEST_F(Pool, FloatsUpOnceNothingTellsItsDepth) {
    release_at_depth(2.0);
    sensors.depth = sensors.dvl = false;
    EXPECT_TRUE(until([this] { return !error.z_measured; }, 5.0));
    fly(25.0);
    EXPECT_GT(hull.state.position.z(), -1.0);
    EXPECT_LT(tilt(), 5.0 * DEG) << "it does not keep level on the way";
}

TEST_F(Pool, IgnoresWhatIsNoMeasurement) {
    release_at_depth(1.0);
    garbled = true;  // every other message has a NaN or no orientation in it
    EXPECT_LT(most(5.0, [&] { return distance({0.0, 0.0, -1.0, 0.0}); }), 0.05);
}

// --- Commands

TEST_F(Pool, RejectsWhatMakesNoSenseAndGoesOnWithWhatItHad) {
    release_at_depth(1.0);
    const Target target{3.0, 0.0, -1.0, 0.0};
    go(target);
    const std::uint64_t good = status.command_id;
    std::map<std::string, MotionSetpoint> wrong;
    wrong["not a number"] = to({NAN, 0.0, -1.0, 0.0});
    wrong["pitch near the vertical"] = to(target);
    wrong["pitch near the vertical"].position[PITCH] = 1.5;
    wrong["unknown mode"] = to(target);
    wrong["unknown mode"].mode[Z] = 9;
    wrong["unknown frame"] = to(target);
    wrong["unknown frame"].velocity_frame = 7;
    wrong["x and y apart"].mode[X] = POSITION;
    wrong["endless timeout"] = to(target);
    wrong["endless timeout"].timeout = std::numeric_limits<double>::infinity();
    wrong["too fast"] = to(target, 1.5);
    wrong["below the bottom"].mode[Z] = POSITION;
    wrong["below the bottom"].altitude = true;
    wrong["below the bottom"].position[Z] = -0.5;
    for (const auto& [name, msg] : wrong) {
        const std::uint64_t id = send(msg);
        EXPECT_EQ(error.rejected_id, id) << name;
        EXPECT_TRUE(status.command_rejected) << name;
    }
    fly(14.0);
    EXPECT_LT(distance(target), 0.05);
    go({3.0, 0.0, -1.5, 0.0});
    EXPECT_TRUE(accepted());
    EXPECT_GT(status.command_id, good);
}

TEST_F(Pool, OnceLetGoOnlyACommandToMoveStartsIt) {
    release_at_depth(1.0);
    MotionSetpoint half;  // of the axes, then the others
    half.mode = {EFFORT, EFFORT, EFFORT, KEEP, KEEP, KEEP};
    MotionSetpoint rest;
    rest.mode = {KEEP, KEEP, KEEP, EFFORT, EFFORT, EFFORT};
    MotionSetpoint briefly = nothing();
    briefly.timeout = 0.2;
    for (const std::vector<MotionSetpoint>& way : {std::vector{nothing()}, {half, rest}, {briefly}}) {
        go({0.0, 0.0, -1.0, 0.0});
        fly(2.0);
        ASSERT_TRUE(pushing());
        for (const MotionSetpoint& msg : way) {
            EXPECT_FALSE(status.let_go);
            send(msg);
        }
        fly(DT);
        EXPECT_TRUE(status.let_go);
        EXPECT_TRUE(still(2.0));
        // A mission's last words come late, a joystick is at rest, a sensor comes and goes.
        MotionSetpoint stop;
        stop.mode = {HOLD, HOLD, HOLD, POSITION, POSITION, HOLD};
        send(stop);
        MotionSetpoint joystick;
        joystick.mode = {VELOCITY, VELOCITY, VELOCITY, KEEP, KEEP, VELOCITY};
        send(joystick);
        sensors.dvl = false;
        fly(2.0);
        sensors.dvl = true;
        EXPECT_TRUE(still(2.0));
        EXPECT_TRUE(status.let_go);
    }
    go({0.0, 0.0, -1.0, 0.0});
    EXPECT_TRUE(until([this] { return pushing() && !status.let_go; }, 1.0));
}

// --- Something in the way

TEST_F(Pool, DoesNotDreamItselfThroughAWall) {
    release_at_depth(1.0);
    hull.wall = 1.5;
    go({5.0, 0.0, -1.0, 0.0});
    ASSERT_TRUE(until([this] { return says("sensors", "something holds the vehicle"); }, 20.0));
    // Without the DVL the estimate goes by what sub_control says, and would walk on.
    sensors.dvl = false;
    fly(8.0);
    EXPECT_LT(drift(), 0.4);
    // Sent back, it is off at once, and nothing of what pressed it there holds it.
    go({0.0, 0.0, -1.0, 0.0});
    fly(5.0);
    EXPECT_LT(place().x, 1.1);
    sensors.dvl = true;
    fly(12.0);
    EXPECT_LT(distance({0.0, 0.0, -1.0, 0.0}), 0.05);
    EXPECT_EQ(diagnostics["sensors"], "all fresh");
}

// --- Anything

// Whatever happens in whatever order, the laws hold, and once all is well it flies.
class Chaos : public Pool, public ::testing::WithParamInterface<unsigned> {};

INSTANTIATE_TEST_SUITE_P(Seeds, Chaos, ::testing::Range(0U, 12U));

TEST_P(Chaos, BreaksNoLawAndNothingForGood) {
    std::mt19937 random(GetParam());
    const auto pick = [&](int n) { return std::uniform_int_distribution(0, n - 1)(random); };
    const auto number = [&](double most) { return std::uniform_real_distribution(-most, most)(random); };
    std::string story;
    release_at_depth(1.0);
    for (int k = 0; k < 60 && !HasFatalFailure(); ++k) {
        SCOPED_TRACE(story);
        switch (pick(10)) {
            case 0:
                kill(true);
                story += "kill ";
                break;
            case 1:
            case 2:
                kill(false);
                story += "release ";
                break;
            case 3:
                send(nothing());
                story += "let go ";
                break;
            case 4: {
                bool* const all[] = {&sensors.ekf, &sensors.imu, &sensors.dvl, &sensors.depth, &sensors.altitude};
                const int which = pick(5);
                *all[which] = !*all[which];
                story += std::format("sensor {} {} ", which, *all[which] ? "on" : "off");
                break;
            }
            case 5:
                start_ekf();
                story += "new EKF ";
                break;
            case 6: {
                const int t = pick(NUM_THRUSTERS);
                break_thruster(t, pick(3) == 0);
                story += std::format("thruster {} {} ", t, hull.effectiveness[t]);
                break;
            }
            default: {
                MotionSetpoint msg;
                for (int axis = 0; axis < NUM_DOF; ++axis) {
                    msg.mode[axis] = static_cast<std::uint8_t>(pick(5));
                    msg.position[axis] = number(3.0);
                    msg.velocity[axis] = number(0.6);
                    msg.effort[axis] = number(axis < ROLL ? 60.0 : 4.0);
                }
                msg.mode[Y] = msg.mode[X];
                msg.velocity_frame = static_cast<std::uint8_t>(pick(2));
                msg.timeout = pick(2) == 0 ? 0.0 : std::fabs(number(3.0));
                msg.altitude = pick(4) == 0;
                send(msg);
                story += std::format("command {}{}{}{}{}{} ", msg.mode[0], msg.mode[1], msg.mode[2], msg.mode[3],
                                     msg.mode[4], msg.mode[5]);
            }
        }
        fly(std::fabs(number(3.0)));
    }
    SCOPED_TRACE(story);
    sensors = {};
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        break_thruster(t, false);
    }
    ASSERT_NO_FATAL_FAILURE(release());
    go({1.0, 0.0, -1.0, 0.5});
    fly(25.0);
    EXPECT_LT(distance({1.0, 0.0, -1.0, 0.5}), 0.05);
}
