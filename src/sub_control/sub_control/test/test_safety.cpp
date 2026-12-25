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

class HindranceTest : public ::testing::Test {
   protected:
    // So long the DVL has it go at that speed, however it is pulled.
    void swims(double seconds, double speed, const Eigen::Vector2d& pull) {
        for (int i = 0; i < static_cast<int>(std::round(seconds / 0.25)); ++i) {
            hindrance.measured(time += 0.25, speed, pull);
        }
    }
    // After a silence, with its heading off by so much while its reference's turns at `rate`.
    bool holds(const Eigen::Vector2d& pull, double silence = 0.0, double heading_error = 0.0, double rate = 0.0) {
        return hindrance.holds(time + silence, pull, heading_error, rate);
    }

    const Eigen::Vector2d ahead{0.5, 0.1};  // [m/s]
    Hindrance hindrance;
    double time{100.0};
};

TEST_F(HindranceTest, HoldsAVehicleThatDoesNotFollow) {
    // It sets off slowly, is there, hovers a little beside where it should, and goes on with half its thrust.
    swims(1.0, 0.02, {0.04, 0.0});
    swims(0.75, 0.03, {0.15, 0.0});
    swims(2.0, 0.2, ahead);
    EXPECT_FALSE(holds(ahead));
    swims(5.0, 0.0, {0.1, 0.1});
    EXPECT_FALSE(holds({0.1, 0.1}));
    swims(4.0, 0.16, ahead);
    EXPECT_FALSE(holds(ahead));
    // It runs against something, and pushes.
    swims(1.0, 0.03, ahead);
    EXPECT_FALSE(holds(ahead));
    swims(0.25, 0.03, ahead);
    EXPECT_TRUE(holds(ahead));
    // The DVL falls silent: nothing has changed until it is sent back. Then it may try again.
    EXPECT_FALSE(hindrance.silent(time + 0.5));
    EXPECT_TRUE(hindrance.silent(time + 0.7));
    EXPECT_TRUE(holds({0.3, -0.1}, 5.0));
    EXPECT_FALSE(holds(-ahead, 6.0));
    EXPECT_FALSE(holds(ahead, 7.0));
    // It slips past.
    time += 7.0;
    swims(2.0, 0.0, ahead);
    EXPECT_TRUE(holds(ahead));
    swims(0.25, 0.4, ahead);
    EXPECT_FALSE(holds(ahead));
}

TEST_F(HindranceTest, TwoSlowReadingsHoldItOnceTheDvlIsSilent) {
    swims(1.0, 0.5, ahead);
    swims(0.25, 0.0, ahead);
    EXPECT_FALSE(holds(ahead, 0.7));
    swims(0.25, 0.0, ahead);
    EXPECT_FALSE(holds(ahead, 0.5));
    EXPECT_TRUE(holds(ahead, 0.7));
    EXPECT_FALSE(holds(-ahead, 0.8));
}

TEST_F(HindranceTest, WhatTurnsItInASilenceHoldsIt) {
    swims(1.0, 0.5, ahead);
    EXPECT_FALSE(holds(ahead, 0.3, 0.2)) << "the next reading may still come";
    EXPECT_FALSE(holds(ahead, 0.7, 0.1)) << "as it always is by a little";
    EXPECT_FALSE(holds({0.1, 0.0}, 0.7, 0.2)) << "it only waits";
    EXPECT_TRUE(holds(ahead, 0.7, 0.2));
    // Without thrust its heading comes back, which does not say that the way is free.
    EXPECT_TRUE(holds(ahead, 3.0, 0.0));
    // Sent back it swings over, and is free. Then the next thing may be in its way.
    EXPECT_FALSE(holds(-ahead, 3.1, -0.2));
    EXPECT_FALSE(holds(-ahead, 5.0, -0.2));
    EXPECT_TRUE(holds(-ahead, 5.2, -0.2));
    // Nor is it held if it was told to turn, and does not keep up.
    swims(1.0, 0.5, ahead);
    EXPECT_FALSE(holds(ahead, 0.7, 0.3, 1.0));
    EXPECT_FALSE(holds(ahead, 2.6, 0.3));
    EXPECT_TRUE(holds(ahead, 2.8, 0.3));
}

TEST_F(HindranceTest, TheSilenceOfADvlThatWasNeverHeardCounts) {
    EXPECT_FALSE(hindrance.silent(time));
    EXPECT_FALSE(holds(ahead, 0.0, 0.2));
    EXPECT_FALSE(holds(ahead, 0.5, 0.2));
    EXPECT_TRUE(holds(ahead, 0.7, 0.2));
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
