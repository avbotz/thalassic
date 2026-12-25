#include "sub_control/safety.hpp"

#include <gtest/gtest.h>
#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <format>
#include <limits>

namespace {

constexpr double MAX_LEAD = 0.25;
constexpr double INF = std::numeric_limits<double>::infinity();

ArmingInputs fresh() { return {true, 0.02, 0.02, 0.01, 0.1}; }

}  // namespace

TEST(MessageAge, MissingAndFarFutureStampsAreStale) {
    EXPECT_EQ(message_age(std::nullopt, 100.0, MAX_LEAD), INF);
    // The clock went back (simulator restarted) or the sender's clock is ahead.
    EXPECT_EQ(message_age(101.0, 100.0, MAX_LEAD), INF);
}

TEST(MessageAge, NearFutureStampsAreFresh) {
    // The simulator's /clock trails its sensor stamps by a few milliseconds.
    EXPECT_DOUBLE_EQ(message_age(100.004, 100.0, MAX_LEAD), 0.0);
    EXPECT_DOUBLE_EQ(message_age(100.0 + MAX_LEAD, 100.0, MAX_LEAD), 0.0);
}

TEST(MessageAge, TheLeadAllowedIsTheCallers) {
    EXPECT_DOUBLE_EQ(message_age(100.1, 100.0, MAX_LEAD), 0.0);
    EXPECT_EQ(message_age(100.1, 100.0, 0.05), INF);
}

TEST(MessageAge, PastStampsAgeByTheirStamp) {
    EXPECT_NEAR(message_age(99.25, 100.0, MAX_LEAD), 0.75, 1e-12);
    // A DVL clock that lags the vehicle's by minutes looks like no DVL at all.
    EXPECT_NEAR(message_age(-200.0, 100.0, MAX_LEAD), 300.0, 1e-12);
}

TEST(ArmingBlockers, NothingBlocksAFreshVehicleAfterAKill) {
    EXPECT_TRUE(arming_blockers(fresh(), ArmingLimits{}).empty());
}

TEST(ArmingBlockers, AReleaseWithoutAKillSinceStartupBlocksUnlessNotRequired) {
    ArmingInputs inputs = fresh();
    inputs.kill_cycle_seen = false;
    EXPECT_EQ(arming_blockers(inputs, ArmingLimits{}).size(), 1u);
    ArmingLimits limits;
    limits.require_kill_cycle = false;
    EXPECT_TRUE(arming_blockers(inputs, limits).empty());
}

TEST(ArmingBlockers, EachStaleSensorBlocks) {
    for (double ArmingInputs::* age :
         {&ArmingInputs::state_age, &ArmingInputs::imu_age, &ArmingInputs::z_variance, &ArmingInputs::depth_age}) {
        ArmingInputs inputs = fresh();
        inputs.*age = 5.0;
        EXPECT_EQ(arming_blockers(inputs, ArmingLimits{}).size(), 1u);
        inputs.*age = INF;
        EXPECT_EQ(arming_blockers(inputs, ArmingLimits{}).size(), 1u);
    }
    ArmingInputs inputs = fresh();
    inputs.kill_cycle_seen = false;
    inputs.state_age = inputs.imu_age = inputs.depth_age = inputs.z_variance = INF;
    // Without depth messages the variance says nothing new.
    EXPECT_EQ(arming_blockers(inputs, ArmingLimits{}).size(), 4u);
}

TEST(ArmingBlockers, NanAgeBlocks) {
    ArmingInputs inputs = fresh();
    inputs.imu_age = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(arming_blockers(inputs, ArmingLimits{}).size(), 1u);
    inputs = fresh();
    inputs.z_variance = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(arming_blockers(inputs, ArmingLimits{}).size(), 1u);
}

namespace {

VehicleState at(double x, double y, double yaw, double vx = 0.0, double yaw_rate = 0.0) {
    VehicleState s;
    s.position = {x, y, -1.0};
    s.orientation = quaternion_from_rpy({0.05, -0.1, yaw});
    s.linear_velocity = {vx, 0.0, 0.0};
    s.angular_velocity = euler_rates_to_body({0.05, -0.1, yaw}, {0.0, 0.0, yaw_rate});
    return s;
}

// Where a point given in the new frame lies in the old one.
Eigen::Vector2d in_old(const Eigen::Isometry2d& shift, double x, double y) { return shift * Eigen::Vector2d(x, y); }

}  // namespace

TEST(FrameShift, MotionIsNotOne) {
    EXPECT_FALSE(frame_shift(at(1, 2, 3.1), at(1, 2, 3.1), 0.02, false, std::nullopt));
    // A correction once the DVL is back, and drifting to a stop while there was no estimate.
    EXPECT_FALSE(frame_shift(at(1, 2, 0), at(1.4, 2, 0), 0.02, false, std::nullopt));
    EXPECT_FALSE(frame_shift(at(1, 2, 0, 0.6), at(2, 2, 0.1), 3.0, false, std::nullopt));
}

TEST(FrameShift, AHeadingPutRightAfterAGapIsNotOne) {
    // Without the IMU the estimate turned on for a second and a half; now that is back.
    EXPECT_FALSE(frame_shift(at(1, 2, 2.4), at(1, 2, 1.6), 0.02, false, 1.6));
}

TEST(FrameShift, ARestartedEstimateCountsFromWhereTheVehicleWas) {
    const auto shift = frame_shift(at(4, -1, 1.5), at(0, 0, 0), 0.6, true, std::nullopt);
    ASSERT_TRUE(shift);
    EXPECT_TRUE(in_old(*shift, 0, 0).isApprox(Eigen::Vector2d(4, -1), 1e-6));
    // Ahead of the vehicle is ahead of it in both.
    EXPECT_NEAR((in_old(*shift, 1, 0) - Eigen::Vector2d(4 + std::cos(1.5), -1 + std::sin(1.5))).norm(), 0.0, 1e-6);
    // Too close for anything but the publisher to tell.
    EXPECT_FALSE(frame_shift(at(0.1, 0, 0.05), at(0, 0, 0), 0.6, false, std::nullopt));
    EXPECT_TRUE(frame_shift(at(0.1, 0, 0.05), at(0, 0, 0), 0.6, true, std::nullopt));
}

TEST(FrameShift, TheImuSaysWhatWasTurnedMeanwhile) {
    // Two seconds without an EKF, in the middle of a turn that was over before it was back.
    const auto shift = frame_shift(at(4, -1, 0.5, 0.0, 1.0), at(0, 0, 0.1), 2.0, true, 0.8);
    ASSERT_TRUE(shift);
    EXPECT_NEAR(Eigen::Rotation2Dd(shift->rotation()).smallestAngle(), 0.7, 1e-6);
    // Without it, the turning rate has to do, for as long as a vehicle coasts.
    const auto guess = frame_shift(at(4, -1, 0.5, 0.0, 1.0), at(0, 0, 0.1), 2.0, true, std::nullopt);
    ASSERT_TRUE(guess);
    EXPECT_NEAR(Eigen::Rotation2Dd(guess->rotation()).smallestAngle(), 1.4, 0.02);
}

TEST(FrameShift, AJumpBeyondTheVehiclesSpeedIsOne) {
    const auto shift = frame_shift(at(3, 1, 0.4), at(8, 1, 0.4), 0.02, false, 0.4);
    ASSERT_TRUE(shift);
    EXPECT_NEAR((in_old(*shift, 8, 1) - Eigen::Vector2d(3, 1)).norm(), 0.0, 1e-6);
    // Unless it was that unsure of where it is.
    EXPECT_FALSE(frame_shift(at(3, 1, 0.4), at(8, 1, 0.4), 0.02, false, 0.4, 6.0));
}

TEST(AxisRoles, FollowWhatIsMeasuredAndMoveable) {
    std::array<bool, NUM_DOF> all;
    all.fill(true);
    AxisRoles roles = axis_roles(true, false, true, all);
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        EXPECT_TRUE(roles.feedback[axis]);
        EXPECT_FALSE(roles.follows[axis]);
    }
    EXPECT_FALSE(roles.holds[X] || roles.holds[Z]);
    // No DVL: x and y go on without feedback but with what was learnt, then not at all. Depth and attitude do not care.
    roles = axis_roles(false, true, true, all);
    EXPECT_FALSE(roles.feedback[X] || roles.feedback[Y] || roles.follows[X] || roles.follows[Y]);
    EXPECT_TRUE(roles.holds[X] && roles.holds[Y] && !roles.holds[Z]);
    EXPECT_TRUE(roles.feedback[Z] && roles.feedback[YAW]);
    roles = axis_roles(false, false, true, all);
    EXPECT_TRUE(roles.follows[X] && roles.follows[Y] && !roles.follows[Z] && !roles.holds[X]);
    // No depth: z is left to the hull.
    roles = axis_roles(true, false, false, all);
    EXPECT_TRUE(roles.follows[Z] && !roles.feedback[Z] && !roles.holds[Z] && roles.feedback[X]);
}

TEST(AxisRoles, LosingSwayDoesNotStopSurge) {
    std::array<bool, NUM_DOF> controllable;
    controllable.fill(true);
    controllable[Y] = false;
    controllable[PITCH] = false;
    const AxisRoles roles = axis_roles(true, false, true, controllable);
    EXPECT_FALSE(roles.follows[X] || roles.follows[Y]);
    EXPECT_TRUE(roles.feedback[X]);
    EXPECT_FALSE(roles.feedback[Y]);
    EXPECT_TRUE(roles.follows[PITCH]);
    EXPECT_FALSE(roles.feedback[PITCH]);
}

TEST(AxisRoles, ThrustersThatOnlyPushDiagonallyLeaveItsPlaceAlone) {
    std::array<bool, NUM_DOF> controllable;
    controllable.fill(true);
    controllable[Y] = false;
    const AxisRoles roles = axis_roles(true, false, true, controllable, false);
    EXPECT_TRUE(roles.follows[X] && roles.follows[Y]);
    EXPECT_FALSE(roles.feedback[X] || roles.feedback[Y]);
    EXPECT_TRUE(roles.feedback[Z] && roles.feedback[YAW]);
}

TEST(Hindrance, HoldsAVehicleThatDoesNotFollow) {
    const Eigen::Vector2d ahead(0.5, 0.1);
    Hindrance hindrance;
    double time = 100.0;
    // It stands there, without a reading for so long.
    const auto holds = [&](const Eigen::Vector2d& pull, double x = 0.0, double y = 0.0, double silent = 0.0) {
        return hindrance.holds(time + silent, {x, y}, pull);
    };
    EXPECT_FALSE(holds(ahead));
    // The EKF is right about its speed.
    const auto swims = [&](double seconds, double speed, const Eigen::Vector2d& pull) {
        for (double left = seconds; left > 1e-9; left -= 0.25) {
            hindrance.measured(time += 0.25, {speed, 0.0}, speed, pull);
            EXPECT_EQ(hindrance.stopped(time), 0);
        }
    };
    // It sets off slowly, and is there.
    swims(1.0, 0.02, {0.04, 0.0});
    swims(0.75, 0.03, {0.15, 0.0});
    swims(2.0, 0.2, ahead);
    EXPECT_FALSE(holds(ahead));
    // It hovers, a little beside where it should.
    swims(5.0, 0.0, {0.1, 0.1});
    EXPECT_FALSE(holds({0.1, 0.1}));
    // It runs against something, and pushes.
    swims(0.75, 0.1, ahead);
    EXPECT_FALSE(holds(ahead));
    swims(1.0, 0.03, ahead);
    EXPECT_TRUE(holds(ahead));
    // The DVL falls silent: nothing has changed, unless it is to go back. Nor if it is to stay.
    EXPECT_FALSE(hindrance.silent(time + 0.5));
    EXPECT_TRUE(hindrance.silent(time + 0.7));
    EXPECT_TRUE(holds({0.3, -0.1}, 2.0, 1.0, 0.7));
    EXPECT_FALSE(holds({-0.2, 0.0}, 2.0, 1.0, 0.8));
    EXPECT_FALSE(holds(Eigen::Vector2d::Zero(), 2.0, 1.0, 0.9));
    // From where it has backed off to it can go around that; but straight on it comes up against it again.
    EXPECT_FALSE(holds(ahead, 1.5, 0.9, 5.0));
    EXPECT_FALSE(holds({0.1, 0.5}, 1.5, 1.0, 6.0));
    EXPECT_FALSE(holds(ahead, 1.8, 1.7, 7.0));
    EXPECT_FALSE(holds(ahead, 2.6, 1.7, 8.0));
    EXPECT_TRUE(holds(ahead, 1.95, 1.0, 9.0));
    EXPECT_TRUE(holds(ahead, 2.3, 1.1, 10.0));
    time += 2.75;
    swims(0.25, 0.4, ahead);
    EXPECT_FALSE(holds(ahead));
    swims(2.0, 0.0, ahead);
    EXPECT_TRUE(holds(ahead));
    // Slow, against a current or with half its thrust, is not held; and it need not be pulled hard to be.
    swims(4.0, 0.16, ahead);
    EXPECT_FALSE(holds(ahead));
    swims(2.0, 0.0, {0.3, 0.0});
    EXPECT_TRUE(holds(ahead));
    hindrance.reset();
    EXPECT_FALSE(holds(ahead));
    EXPECT_FALSE(hindrance.silent(time + 5.0)) << "nobody has heard it yet";
}

TEST(Hindrance, SaysOnceThatItIsLeft) {
    const Eigen::Vector2d ahead(0.5, 0.1), still(0.0, 0.0);
    Hindrance hindrance;
    double time = 100.0;
    const auto held = [&] {
        for (int i = 0; i < 8; ++i) {
            hindrance.measured(time += 0.25, Eigen::Vector2d::Zero(), 0.0, ahead);
        }
        return hindrance.holds(time, Eigen::Vector2d::Zero(), ahead);
    };
    EXPECT_FALSE(hindrance.left(still, -ahead)) << "nothing has held it";
    ASSERT_TRUE(held());
    EXPECT_FALSE(hindrance.left(still, ahead));
    EXPECT_FALSE(hindrance.left(still, still));
    EXPECT_TRUE(hindrance.left(still, -ahead));
    EXPECT_FALSE(hindrance.left(still, -ahead)) << "once";
    // On its way back before the reference has come back past it.
    ASSERT_TRUE(held());
    EXPECT_FALSE(hindrance.left({-0.3, 0.0}, ahead));
    EXPECT_TRUE(hindrance.left({-0.3, 0.0}, -ahead));
    // It got past it, and is sent back later.
    ASSERT_TRUE(held());
    EXPECT_FALSE(hindrance.left({0.3, 0.0}, ahead));
    EXPECT_FALSE(hindrance.left(still, -ahead));
}

class Collision : public ::testing::Test {
   protected:
    // What it makes of the DVL's next reading, `after` [s] the last, while the EKF has the vehicle go at `estimated`.
    int reads(double x, double y, double estimated, double after = 0.1) {
        hindrance.measured(time += after, {x, y}, estimated, ahead);
        return hindrance.stopped(time);
    }

    bool holds(const Eigen::Vector2d& pull, double silent = 0.0, const Eigen::Vector2d& at = Eigen::Vector2d::Zero()) {
        return hindrance.holds(time + silent, at, pull);
    }

    const Eigen::Vector2d ahead{0.5, 0.1};  // [m/s] the pull on it
    Hindrance hindrance;
    double time{100.0};
};

TEST_F(Collision, TurnsAVehicleWhileNobodyHearsHowFastItGoes) {
    double heading = 0.05;  // [rad] off its reference's, as it always is by a little
    double rate = 0.0;
    const auto held = [&](double silent, const Eigen::Vector2d& pull) {
        hindrance.turned(time + silent, heading, rate, pull);
        return holds(pull, silent);
    };
    reads(0.5, 0.0, 0.5);
    EXPECT_FALSE(held(0.0, ahead));
    heading = 0.2;
    EXPECT_FALSE(held(0.3, ahead)) << "the next reading may still come";
    EXPECT_TRUE(held(0.7, ahead));
    // Without thrust its heading comes back. That does not say that the way is free, or the estimate would walk on bit
    // by bit.
    heading = 0.05;
    EXPECT_TRUE(held(3.0, ahead));
    // Sent back, it swings over, and is free to go. Then it may try again: that may have been something that gives way.
    heading = -0.2;
    EXPECT_FALSE(held(3.1, -ahead)) << "it cannot get free";
    EXPECT_FALSE(held(3.2, -ahead));
    heading = 0.05;
    EXPECT_FALSE(held(6.0, ahead));
    // On its way, still by dead reckoning, it comes up against something else.
    heading = -0.15;
    EXPECT_TRUE(held(7.0, ahead));
    // The DVL has it go on, with its heading as far off as before.
    reads(0.5, 0.0, 0.5);
    EXPECT_FALSE(held(0.0, ahead));
    EXPECT_FALSE(held(0.7, ahead));
    // Nothing is in the way of one that waits somewhere,
    heading = 0.2;
    EXPECT_FALSE(held(0.8, 0.1 * ahead));
    // or that was told to turn, and does not keep up, or goes on for a moment.
    reads(0.5, 0.0, 0.5);
    EXPECT_FALSE(held(0.0, ahead));
    rate = 1.0;
    heading = -0.2;
    EXPECT_FALSE(held(0.7, ahead));
    rate = 0.0;
    heading = 0.4;
    EXPECT_FALSE(held(0.9, ahead));
    // Some seconds later that turn is no excuse any more.
    heading = 0.2;
    for (double silent = 1.0; silent < 10.0; silent += 0.02) {
        ASSERT_FALSE(held(silent, ahead)) << silent;
    }
    heading = 0.4;
    EXPECT_TRUE(held(10.0, ahead));
}

TEST_F(Collision, WhichTheReadingsToldOfIsNoneOnTheWayBack) {
    // Something holds it, by the DVL. It is sent back, comes free, swings over, and the DVL falls silent.
    for (int i = 0; i < 15; ++i) {
        reads(0.0, 0.0, 0.0);
        hindrance.turned(time, 0.3, 0.0, ahead);
    }
    ASSERT_TRUE(holds(ahead));
    hindrance.turned(time + 0.7, -0.2, 0.0, -ahead);
    EXPECT_FALSE(holds(-ahead, 0.7));
    EXPECT_TRUE(holds(ahead, 0.7)) << "that is still there";
}

TEST_F(Collision, IsNoticedAnyWayThatItIsSentInASilence) {
    // It set off ahead, and got there. The DVL falls silent, and it is sent back to where it came from.
    reads(0.0, 0.0, 0.0);
    reads(0.5, 0.0, 0.5);
    hindrance.measured(time += 0.1, Eigen::Vector2d::Zero(), 0.0, Eigen::Vector2d::Zero());
    hindrance.turned(time, 0.0, 0.0, Eigen::Vector2d::Zero());
    hindrance.turned(time + 2.0, 0.2, 0.0, -ahead);
    EXPECT_TRUE(holds(-ahead, 2.0));
}

TEST_F(Collision, IsNoticedOnTheWayHomeFromAnEarlierOneToo) {
    const auto held = [&](double silent, double heading, const Eigen::Vector2d& pull, const Eigen::Vector2d& at) {
        hindrance.turned(time + silent, heading, 0.0, pull);
        return holds(pull, silent, at);
    };
    reads(0.5, 0.0, 0.5);
    EXPECT_FALSE(held(0.0, 0.0, ahead, {0.0, 0.0}));
    ASSERT_TRUE(held(1.0, 0.2, ahead, {1.0, 0.0}));
    // Sent back, it swings over; it gets past, and all is well for a while.
    EXPECT_FALSE(held(1.1, -0.2, -ahead, {1.0, 0.0}));
    EXPECT_FALSE(held(3.0, 0.0, -ahead, {0.6, 0.0}));
    EXPECT_FALSE(held(5.0, 0.0, {0.0, 0.5}, {0.6, 0.6}));
    EXPECT_FALSE(held(9.0, 0.0, ahead, {4.0, 0.6}));
    // Home again it comes up against the same thing, from its other side.
    EXPECT_FALSE(held(15.0, 0.0, -ahead, {2.0, 0.0}));
    EXPECT_TRUE(held(17.0, 0.2, -ahead, {1.2, 0.0}));
}

TEST_F(Collision, IsNoticedIfTheDvlWasNeverHeard) {
    EXPECT_FALSE(hindrance.silent(time));
    hindrance.turned(time, 0.05, 0.0, ahead);
    EXPECT_FALSE(holds(ahead));
    hindrance.turned(time + 20.0, 0.08, 0.0, ahead);
    EXPECT_FALSE(holds(ahead, 20.0));
    hindrance.turned(time + 21.0, 0.25, 0.0, ahead);
    EXPECT_TRUE(holds(ahead, 21.0));
}

TEST_F(Collision, IsNotWhatAVehicleThatSwingsTakesItselfFor) {
    // Its gains do not fit: its heading goes to and fro by 0.15 rad.
    for (int i = 0; i < 80; ++i) {
        reads(0.5, 0.0, 0.5);
        hindrance.turned(time, 0.15 * std::sin(time), 0.0, ahead);
    }
    for (double silent = 0.0; silent < 7.0; silent += 0.02) {
        hindrance.turned(time + silent, 0.15 * std::sin(time + silent), 0.0, ahead);
        ASSERT_FALSE(holds(ahead, silent)) << silent;
    }
    hindrance.turned(time + 7.0, 0.5, 0.0, ahead);
    EXPECT_TRUE(holds(ahead, 7.0));
}

TEST_F(Collision, StopsAVehicleAtOnce) {
    reads(0.5, 0.0, 0.5);
    EXPECT_EQ(reads(0.02, 0.05, 0.5), 0);
    EXPECT_EQ(reads(0.01, -0.02, 0.5), 0);
    EXPECT_FALSE(holds(ahead));
    EXPECT_EQ(reads(0.0, 0.0, 0.5), 3);
    EXPECT_TRUE(holds(ahead));
    EXPECT_FALSE(holds(-ahead));
    EXPECT_EQ(hindrance.stopped(time + 5.0), 0) << "once is enough";
    // The EKF has heard: there is nothing more to tell it.
    EXPECT_EQ(reads(0.0, 0.0, 0.05), 0);
    EXPECT_TRUE(holds(ahead));
    // It slips past.
    EXPECT_EQ(reads(0.2, 0.0, 0.05), 0);
    EXPECT_FALSE(holds(ahead));
    // It is only slowed down, and goes on along something.
    reads(0.2, 0.1, 0.5);
    reads(0.2, 0.15, 0.5);
    EXPECT_EQ(reads(0.2, 0.12, 0.5), 3);
    EXPECT_FALSE(holds(ahead));
}

TEST_F(Collision, IsNotWhatTheDvlMakesUp) {
    // One or two readings may be nonsense, and so may more that contradict each other.
    for (const int wrong : {1, 2}) {
        for (int i = 0; i < wrong; ++i) {
            EXPECT_EQ(reads(0.02, 0.0, 0.5), 0);
        }
        EXPECT_EQ(reads(0.5, 0.0, 0.5), 0);
        EXPECT_FALSE(holds(ahead)) << wrong;
    }
    for (const double y : {0.0, 0.15, 0.0, -0.15}) {
        EXPECT_EQ(reads(0.05, y, 0.5), 0) << y;
    }
    for (const double y : {0.1, -0.1, 0.1, -0.1}) {
        EXPECT_EQ(reads(0.1, y, 0.5), 0) << "as fast, but another way: " << y;
    }
    reads(0.5, 0.0, 0.5);
    // Those before a gap are of another time.
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(reads(0.0, 0.0, 0.5, 0.7), 0);
    }
}

TEST_F(Collision, IsNotTheDvlsDelay) {
    for (int i = 0; i < 4; ++i) {  // while it sets off
        EXPECT_EQ(reads(0.3, 0.0, 0.4), 0);
    }
    for (int i = 0; i < 4; ++i) {  // and while it brakes
        EXPECT_EQ(reads(0.5, 0.0, 0.25), 0);
    }
    EXPECT_FALSE(holds(ahead));
}

TEST_F(Collision, TakesTwoReadingsIfTheDvlFallsSilent) {
    // At 4 Hz the third one is there by then.
    reads(0.0, 0.0, 0.5);
    reads(0.01, 0.0, 0.5, 0.25);
    EXPECT_EQ(hindrance.stopped(time + 0.5), 0);
    EXPECT_FALSE(holds(ahead));
    EXPECT_EQ(hindrance.stopped(time + 0.65), 2);
    EXPECT_TRUE(holds(ahead, 0.65));
    EXPECT_EQ(hindrance.stopped(time + 0.7), 0);
    // But not one.
    reads(0.5, 0.0, 0.5, 3.0);
    reads(0.0, 0.0, 0.5);
    EXPECT_EQ(hindrance.stopped(time + 3.0), 0);
    EXPECT_FALSE(holds(ahead));
}

TEST(RunMarker, OnlyAFreshOneCounts) {
    const RunMarker marker(std::filesystem::temp_directory_path() / std::format("sub_control_test.{}", getpid()));
    marker.clear();
    EXPECT_FALSE(marker.find(100.0, 5.0));
    ASSERT_TRUE(marker.refresh(100.0, {.pose_resets = 3}));
    EXPECT_TRUE(marker.find(102.0, 5.0));
    EXPECT_FALSE(marker.find(105.1, 5.0));
    EXPECT_FALSE(marker.find(102.0, 0.0));
    EXPECT_FALSE(marker.find(50.0, 5.0));  // from before a reboot
    ASSERT_TRUE(marker.refresh(110.0, {.pose_resets = 4}));
    EXPECT_EQ(marker.find(110.0, 5.0)->pose_resets, 4u);
    marker.clear();
    EXPECT_FALSE(marker.find(110.0, 5.0));
    EXPECT_FALSE(RunMarker("/nonexistent/marker").refresh(1.0, {}));
}

TEST(RunMarker, KeepsWhatItsSuccessorNeeds) {
    const RunMarker marker(std::filesystem::temp_directory_path() / std::format("sub_control_test.{}", getpid()));
    RunState run{
        .pose_resets = 7, .commanded = true, .position = {12.3456, -7.5, -1.25}, .yaw = -3.1, .heading_offset = 0.4};
    run.ekf = {1, 15, 0, 200, 255, 7, 0, 0, 1, 0, 0, 0, 0, 0, 18, 3};
    ASSERT_TRUE(marker.refresh(20.0, run));
    const std::optional<RunState> found = marker.find(21.0, 5.0);
    ASSERT_TRUE(found);
    EXPECT_EQ(found->pose_resets, 7u);
    EXPECT_TRUE(found->commanded);
    EXPECT_EQ(found->ekf, run.ekf);
    EXPECT_TRUE(found->position.isApprox(run.position, 1e-6));
    EXPECT_NEAR(found->yaw, -3.1, 1e-6);
    EXPECT_NEAR(found->heading_offset, 0.4, 1e-6);
    // Never commanded, and no IMU yet to compare the heading with.
    ASSERT_TRUE(marker.refresh(22.0, {.pose_resets = 1, .heading_offset = NAN}));
    EXPECT_FALSE(marker.find(22.0, 5.0)->commanded);
    EXPECT_TRUE(std::isnan(marker.find(22.0, 5.0)->heading_offset));
    marker.clear();
}
