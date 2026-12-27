// The hull goes where sub_control is told to take it, although it is not quite what gains.yaml says.

#include "pool.hpp"

struct Trip {
    const char* name;
    double x, y, z, yaw;  // from 0, 0, -1, 0
    double speed;         // fraction of the limits, 0: all of it
    friend void PrintTo(const Trip& trip, std::ostream* out) { *out << trip.name; }
};

class Trips : public Pool, public ::testing::WithParamInterface<Trip> {};

INSTANTIATE_TEST_SUITE_P(All, Trips,
                         ::testing::Values(Trip{"Dive", 0, 0, -3, 0, 0}, Trip{"Rise", 0, 0, -0.6, 0, 0},
                                           Trip{"Ahead", 4, 0, -1, 0, 0}, Trip{"BackAndAcross", -2, 1.5, -1, 0, 0},
                                           Trip{"HalfTurn", 0, 0, -1, 3.1, 0}, Trip{"TurnRight", 0, 0, -1, -1.2, 0},
                                           Trip{"AllAtOnce", 3, -2, -2, 2, 0}, Trip{"Slowly", 1.5, 0, -1.3, 0, 0.3}),
                         [](const auto& info) { return info.param.name; });

TEST_P(Trips, GoStraightAndLevelAndStayThere) {
    const Trip& trip = GetParam();
    const Target target{trip.x, trip.y, trip.z, trip.yaw};
    release_at_depth(1.0);
    const Eigen::Vector3d start = hull.state.position;
    const Eigen::Vector3d way(trip.x, trip.y, 0.0);
    const double length = way.norm();
    const double pace = trip.speed > 0.0 ? trip.speed : 1.0;

    go(target, trip.speed);
    ASSERT_TRUE(accepted());
    double aside = 0.0;    // [m] of the straight line
    double fastest = 0.0;  // [m/s]
    double tilted = 0.0;
    double took = 0.0;
    const auto arrived = [&] {
        return distance(target) < 0.05 && std::fabs(wrap_angle(place().yaw - target.yaw)) < 2.0 * DEG;
    };
    while (!arrived() && took < 15.0 + (length + 2.0) / (0.4 * pace)) {
        cycle();
        took += DT;
        const Eigen::Vector3d gone = hull.state.position - start;
        if (length > 0.0) {
            aside = std::max(aside, std::fabs(gone.x() * way.y() - gone.y() * way.x()) / length);
        }
        fastest = std::max(fastest, (hull.state.orientation * hull.state.linear_velocity).head<2>().norm());
        tilted = std::max(tilted, tilt());
    }
    ASSERT_TRUE(arrived()) << distance(target) << " m to go after " << took << " s";
    EXPECT_LT(aside, 0.1);
    EXPECT_LT(tilted, 5.0 * DEG);
    EXPECT_LT(fastest, 1.15 * 0.4 * pace) << "faster than gains.yaml's trajectory lets it";
    // And it stays there, which control/error says as well.
    EXPECT_LT(most(10.0, [&] { return distance(target); }), 0.07);
    EXPECT_LT(distance(target), 0.02);
    EXPECT_NEAR(std::hypot(error.pos_error[0], error.pos_error[1], error.pos_error[2]), distance(target), 0.01);
    EXPECT_LT(std::fabs(error.att_error[2]), 1.0 * DEG);
}

// However it lies in the pool when it is released, that is straight ahead from then on.
TEST_F(Pool, FliesTheSamePathWhateverItsHeadingAtTheRelease) {
    std::vector<Target> first;
    for (const double heading : {0.0, 1.3, 3.0, -2.2}) {
        hull = {};
        hull.state.orientation = quaternion_from_rpy({0.0, 0.0, heading});
        hull.state.position = {2.0, -3.0, -1.0};
        ASSERT_NO_FATAL_FAILURE(release());
        go({2.0, 1.0, -1.5, 1.5});
        std::vector<Target> path;
        for (int k = 0; k < 15; ++k) {
            fly(1.0);
            path.push_back(place());
        }
        if (first.empty()) {
            first = path;
        }
        for (std::size_t k = 0; k < path.size(); ++k) {
            EXPECT_LT(distance(first.back()), 0.05) << heading;
            EXPECT_NEAR(path[k].x, first[k].x, 0.02) << heading << " after " << k + 1 << " s";
            EXPECT_NEAR(path[k].y, first[k].y, 0.02) << heading << " after " << k + 1 << " s";
            EXPECT_NEAR(wrap_angle(path[k].yaw - first[k].yaw), 0.0, 1.0 * DEG)
                << heading << " after " << k + 1 << " s";
        }
    }
}

struct Pace {
    const char* name;
    std::uint8_t frame;
    double x, y;            // asked for [m/s]
    double odom_x, odom_y;  // what comes of it, at a yaw of 90 degrees
    friend void PrintTo(const Pace& pace, std::ostream* out) { *out << pace.name; }
};

class Paces : public Pool, public ::testing::WithParamInterface<Pace> {};

INSTANTIATE_TEST_SUITE_P(All, Paces,
                         ::testing::Values(Pace{"Ahead", MotionSetpoint::HEADING, 0.3, 0.0, 0.0, 0.3},
                                           Pace{"ToTheLeft", MotionSetpoint::HEADING, 0.0, 0.2, -0.2, 0.0},
                                           Pace{"AlongX", MotionSetpoint::WORLD, 0.3, 0.0, 0.3, 0.0},
                                           Pace{"FasterThanItMay", MotionSetpoint::WORLD, 0.0, -5.0, 0.0, -0.4}),
                         [](const auto& info) { return info.param.name; });

TEST_P(Paces, AreKeptWithDepthAndHeadingUntilNobodyAsksAnyMore) {
    const Pace& pace = GetParam();
    release_at_depth(1.5);
    go({0.0, 0.0, -1.5, std::numbers::pi / 2});
    fly(10.0);

    MotionSetpoint stream;
    stream.mode = {VELOCITY, VELOCITY, KEEP, KEEP, KEEP, KEEP};
    stream.velocity[X] = pace.x;
    stream.velocity[Y] = pace.y;
    stream.velocity_frame = pace.frame;
    stream.timeout = 0.5;
    for (int k = 0; k < 40; ++k) {  // for longer than the timeout
        send(stream);
        ASSERT_TRUE(accepted());
        fly(0.2);
    }
    const Target from = place();
    for (int k = 0; k < 10; ++k) {
        send(stream);
        fly(0.38);
    }
    const double seconds = 10 * 0.4;
    EXPECT_NEAR((place().x - from.x) / seconds, pace.odom_x, 0.02);
    EXPECT_NEAR((place().y - from.y) / seconds, pace.odom_y, 0.02);
    EXPECT_NEAR(place().z, -1.5, 0.03);
    EXPECT_NEAR(place().yaw, std::numbers::pi / 2, 2.0 * DEG);

    // The stream breaks off: it comes to rest, without going back for where it was when it did.
    fly(6.0);
    const Target rest = place();
    EXPECT_LT(most(5.0, [&] { return distance(rest); }), 0.03);
    EXPECT_GT((rest.x - from.x) * pace.odom_x + (rest.y - from.y) * pace.odom_y, 0.0);
}

TEST_F(Pool, StaysInACurrentAndOnceItIsOver) {
    release_at_depth(1.0);
    const Target here = place();
    hull.current_force = {0.0, 12.0, 0.0};
    EXPECT_LT(most(25.0, [&] { return distance(here); }), 0.25);
    EXPECT_LT(distance(here), 0.03);
    // What it has learnt of the current holds it there while the DVL sees nothing.
    sensors.dvl = false;
    EXPECT_LT(most(10.0, [&] { return distance(here); }), 0.25);
    sensors.dvl = true;
    hull.current_force.setZero();
    EXPECT_LT(most(25.0, [&] { return distance(here); }), 0.3);
    EXPECT_LT(distance(here), 0.03);
}

// As the mission asks for a barrel roll or a look down, on a hull that somebody has trimmed badly.
TEST_F(Pool, TiltsAsItIsAskedToAndLevelsAgain) {
    hull.center_of_buoyancy = {0.015, -0.015, 0.15};
    release_at_depth(1.5);
    for (const auto& [roll, pitch] : {std::pair{0.4, 0.0}, {0.0, -0.4}, {0.0, 0.0}}) {
        MotionSetpoint msg = to({0.0, 0.0, -1.5, 0.0});
        msg.position[ROLL] = roll;
        msg.position[PITCH] = pitch;
        send(msg);
        fly(10.0);
        EXPECT_NEAR(hull.rpy().x(), roll, 2.0 * DEG);
        EXPECT_NEAR(hull.rpy().y(), pitch, 2.0 * DEG);
        EXPECT_LT(distance({0.0, 0.0, -1.5, 0.0}), 0.05);
    }
}

// gains.yaml promises this of its gains for as long as nobody has measured the hull.
TEST_F(Pool, HoldsStillWhateverTheHullWeighs) {
    for (const Eigen::Vector3d& mass : {Eigen::Vector3d(50, 60, 70), Eigen::Vector3d(88, 88, 237)}) {
        hull = {};
        hull.mass = mass;
        release_at_depth(1.0);
        go({2.0, 0.0, -1.6, 1.0});
        fly(30.0);
        EXPECT_LT(most(5.0, [&] { return hull.state.linear_velocity.norm(); }), 0.01) << mass.transpose();
        EXPECT_LT(distance({2.0, 0.0, -1.6, 1.0}), 0.03) << mass.transpose();
    }
}

TEST_F(Pool, StaysBelowTheSurfaceUnlessItIsToSurface) {
    release_at_depth(1.0);
    const auto highest = [&](MotionSetpoint msg) {
        send(msg);
        EXPECT_TRUE(accepted());
        const double z = most(12.0, [&] { return hull.state.position.z(); });
        go({0.0, 0.0, -1.0, 0.0});
        fly(8.0);
        return z;
    };
    constexpr double MIN_DEPTH = 0.5;  // vehicle.yaml's
    MotionSetpoint up = to({0.0, 0.0, 0.0, 0.0});
    EXPECT_NEAR(highest(up), -MIN_DEPTH, 0.03);
    MotionSetpoint climb;
    climb.mode[Z] = VELOCITY;
    climb.velocity[Z] = 0.3;
    EXPECT_NEAR(highest(climb), -MIN_DEPTH, 0.05);
    up.position[Z] = -0.1;
    up.surfacing = true;
    EXPECT_NEAR(highest(up), -0.1, 0.05);
}

TEST_F(Pool, FollowsTheBottomAndKeepsItsDepthOnceItCannotSeeThat) {
    release_at_depth(1.0);
    MotionSetpoint over;
    over.mode[Z] = POSITION;
    over.position[Z] = 1.5;
    over.altitude = true;
    bottom = -3.5;
    send(over);
    fly(12.0);
    EXPECT_TRUE(error.altitude);
    EXPECT_NEAR(hull.state.position.z(), bottom + 1.5, 0.03);
    // A slope
    EXPECT_LT(most(20.0,
                   [&] {
                       bottom += 0.03 * DT;
                       return std::fabs(hull.state.position.z() - bottom - 1.5);
                   }),
              0.1);
    const double depth = hull.state.position.z();
    sensors.altitude = false;
    EXPECT_LT(most(10.0, [&] { return std::fabs(hull.state.position.z() - depth); }), 0.1);
    EXPECT_FALSE(error.altitude);
}

TEST_F(Pool, PushesAsHardAsItIsToldAndHoldsTheRest) {
    release_at_depth(1.0);
    MotionSetpoint push;
    push.mode = {EFFORT, EFFORT, KEEP, KEEP, KEEP, KEEP};
    push.effort[X] = 25.0;
    send(push);
    fly(10.0);
    // Where its drag is as large as that
    const double v = hull.state.linear_velocity.x();
    EXPECT_NEAR(hull.linear_drag[X] * v + hull.quadratic_drag[X] * v * v, 25.0, 1.5);
    EXPECT_NEAR(hull.state.position.z(), -1.0, 0.03);
    EXPECT_LT(std::fabs(place().yaw), 2.0 * DEG);
}

struct Failure {
    std::vector<int> dead;
    bool travels;  // it can still go anywhere
    double tilt;   // [deg] that is all right on the way
    friend void PrintTo(const Failure& failure, std::ostream* out) { *out << ::testing::PrintToString(failure.dead); }
};

class DeadThrusters : public Pool, public ::testing::WithParamInterface<Failure> {};

INSTANTIATE_TEST_SUITE_P(All, DeadThrusters,
                         ::testing::Values(Failure{{0}, true, 2}, Failure{{1}, true, 2}, Failure{{2}, true, 2},
                                           Failure{{3}, true, 2}, Failure{{4}, true, 2}, Failure{{5}, true, 2},
                                           Failure{{6}, true, 2}, Failure{{7}, true, 2},
                                           // Both in front: only the hull's own stability keeps it from tipping over.
                                           Failure{{0, 1}, true, 45}, Failure{{0, 3}, true, 5},
                                           Failure{{4, 5}, false, 2}, Failure{{5, 6}, false, 2}),
                         [](const auto& info) {
                             std::string name = "T";
                             for (const int t : info.param.dead) {
                                 name += std::to_string(t);
                             }
                             return name;
                         });

TEST_P(DeadThrusters, AreFlownAround) {
    release_at_depth(1.0);
    for (const int t : GetParam().dead) {
        break_thruster(t);
    }
    const Target target{2.0, 0.0, -1.6, 0.8};
    go(target);
    double tilted = 0.0;
    for (int k = 0; k < 40; ++k) {
        fly(1.0);
        tilted = std::max(tilted, tilt());
        for (const int t : GetParam().dead) {
            ASSERT_EQ(status.thruster_command[t], 0.0);
        }
    }
    EXPECT_NEAR(place().z, target.z, 0.05);
    EXPECT_NEAR(place().yaw, target.yaw, 3.0 * DEG);
    EXPECT_LT(tilted, GetParam().tilt * DEG);
    if (GetParam().travels) {
        EXPECT_LT(distance(target), 0.1);
    }
}

TEST_F(Pool, ADeadThrusterThatNobodyHasNoticedDoesNotSinkIt) {
    release_at_depth(1.0);
    const Target here = place();
    for (const int t : {0, 3, 4, 6}) {  // two that lift and two that drive
        break_thruster(t, true, false);
        EXPECT_LT(most(20.0, [&] { return tilt(); }), 15.0 * DEG) << t;
        EXPECT_LT(distance(here), 0.1) << t;
        break_thruster(t, false, false);
        fly(15.0);
    }
}

TEST_F(Pool, GivesUpSpeedAndNotDepthWhenThereIsLittleCurrent) {
    release_at_depth(1.0);
    ASSERT_TRUE(set("current_limit", 3.0));
    const Target target{3.0, 0.0, -1.0, 0.5};
    go(target);
    bool limited = false;
    double deeper = 0.0;
    const double drawn = most(40.0, [&] {
        limited = limited || status.current_limited;
        deeper = std::max(deeper, std::fabs(hull.state.position.z() + 1.0));
        double sum = 0.0;
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            sum += thruster_current(status.thruster_command[t], marlin_thrusters()[t].reversed);
        }
        return status.current_limited ? sum : 0.0;
    });
    EXPECT_TRUE(limited);
    EXPECT_LT(drawn, 3.0 + 1e-6);
    EXPECT_LT(deeper, 0.05);
    EXPECT_LT(distance(target), 0.05);
}

TEST_F(Pool, RefusesABatchOfSettingsOfWhichOneIsWrong) {
    release_at_depth(1.0);
    EXPECT_FALSE(set({{"gains.z.kp", 0.0}, {"current_limit", -1.0}}));
    EXPECT_GT(get("gains.z.kp"), 0.0);
    fly(5.0);
    EXPECT_LT(distance({0.0, 0.0, -1.0, 0.0}), 0.03);
}
