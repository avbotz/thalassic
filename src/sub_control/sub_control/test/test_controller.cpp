#include "vehicle_fixture.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace {

constexpr double DEG = std::numbers::pi / 180.0;

double tilt(const Plant& plant) {
    const Vector6d pose = plant.pose();
    return std::max(std::fabs(pose[ROLL]), std::fabs(pose[PITCH]));
}

}  // namespace

TEST(ClosedLoop, DepthStepSettlesWithoutOvershoot) {
    ClosedLoop loop;
    loop.go(0.0, 0.0, -1.0);
    EXPECT_LT(loop.most(30.0, [&] { return -loop.plant.state.position.z(); }), 1.05);
    EXPECT_NEAR(loop.plant.state.position.z(), -1.0, 0.02);
}

TEST(ClosedLoop, LongTransitStaysOnLineAndLevel) {
    ClosedLoop loop;
    loop.run(15.0);  // trim out first
    loop.go(4.0, 1.0, -0.5);
    EXPECT_LT(loop.most(40.0, [&] { return tilt(loop.plant); }), 3.0 * DEG);
    EXPECT_LT((loop.plant.state.position - Eigen::Vector3d(4.0, 1.0, -0.5)).norm(), 0.05);
}

TEST(ClosedLoop, HalfTurnStaysLevel) {
    ClosedLoop loop;
    loop.run(15.0);
    loop.go(0.0, 0.0, 0.0, 3.0);
    EXPECT_LT(loop.most(20.0, [&] { return tilt(loop.plant); }), 3.0 * DEG);
    EXPECT_NEAR(wrap_angle(loop.plant.pose()[YAW] - 3.0), 0.0, 1.0 * DEG);
    EXPECT_LT(loop.plant.state.position.norm(), 0.05);
}

TEST(ClosedLoop, SurgesAtSpeedWhileHoldingDepthAndHeading) {
    ClosedLoop loop;
    loop.go(0.0, 0.0, -1.0);
    loop.run(20.0);
    MotionCommand surge;
    surge.mode[X] = surge.mode[Y] = AxisMode::VELOCITY;
    surge.velocity[X] = 0.3;
    loop.apply(surge);
    loop.run(10.0);
    EXPECT_LT(loop.most(10.0, [&] { return std::fabs(loop.plant.state.position.z() + 1.0); }), 0.05);
    EXPECT_NEAR(loop.plant.state.linear_velocity.x(), 0.3, 0.02);
    EXPECT_LT(std::fabs(loop.plant.pose()[YAW]), 2.0 * DEG);
}

TEST(ClosedLoop, RidesThroughAnUndeclaredVerticalThrusterFailure) {
    ClosedLoop loop;
    loop.go(0.0, 0.0, -1.0);
    loop.run(20.0);
    loop.plant.effectiveness[0] = 0.0;  // dies; nobody tells the controller
    // The integrators carry it while the allocator leans on the dead thruster; declaring it does better (below).
    EXPECT_LT(loop.most(30.0, [&] { return tilt(loop.plant); }), 10.0 * DEG);
    EXPECT_NEAR(loop.plant.state.position.z(), -1.0, 0.05);
    EXPECT_LT(tilt(loop.plant), 3.0 * DEG);
}

TEST(ClosedLoop, DeclaredFailureIsAllocatedAround) {
    ClosedLoop loop;
    loop.go(0.0, 0.0, -1.0);
    loop.run(20.0);
    loop.fail({5});
    loop.go(2.0, 0.0, -1.0, 1.0);
    loop.run(40.0);
    EXPECT_LT((loop.plant.state.position - Eigen::Vector3d(2.0, 0.0, -1.0)).norm(), 0.05);
    EXPECT_NEAR(wrap_angle(loop.plant.pose()[YAW] - 1.0), 0.0, 2.0 * DEG);
    EXPECT_EQ(loop.last.command[5], 0.0);
}

TEST(ClosedLoop, KeepsDepthAfterLosingBothFrontVerticals) {
    ClosedLoop loop;
    loop.go(0.0, 0.0, -1.0);
    loop.run(20.0);
    loop.fail({0, 1});
    ASSERT_FALSE(loop.active[PITCH]);
    loop.run(30.0);
    EXPECT_NEAR(loop.plant.state.position.z(), -1.0, 0.1);
    EXPECT_LT(std::fabs(loop.plant.pose()[ROLL]), 3.0 * DEG);
}

TEST(ClosedLoop, StillGetsThereWithoutTheFrontHorizontals) {
    ClosedLoop loop;
    loop.fail({4, 5});
    ASSERT_FALSE(loop.active[Y]);
    loop.go(2.0, 0.0, -1.0);
    loop.run(40.0);
    EXPECT_NEAR(loop.plant.state.position.x(), 2.0, 0.1);
    EXPECT_LT(std::fabs(loop.plant.pose()[YAW]), 5.0 * DEG);
}

TEST(ClosedLoop, DeadReckonsThroughALostDvl) {
    // Feedforward alone, with a model a pool session would give: it still gets most of the way and stops.
    ClosedLoop loop;
    loop.go(0.0, 0.0, -1.0);
    loop.run(15.0);
    loop.go(4.0, 0.0, -1.0);
    loop.run(3.0);
    loop.active[X] = loop.active[Y] = false;
    loop.limits.translation_leash = 10.0;  // the real estimate follows the reference, the fixture's knows the truth
    loop.run(25.0);
    EXPECT_GT(loop.plant.state.position.x(), 2.5);
    EXPECT_LT(loop.plant.state.position.x(), 5.0);
    EXPECT_LT(loop.plant.state.linear_velocity.norm(), 0.02);
    EXPECT_NEAR(loop.plant.state.position.z(), -1.0, 0.05);
}

TEST(ClosedLoop, WhatItLearntOfACurrentHoldsItWithoutADvl) {
    // The tether pulls sideways, or a current does.
    ClosedLoop loop;
    loop.plant.external_force_world = {0.0, 8.0, 0.0};
    loop.go(0.0, 0.0, -1.0);
    loop.run(40.0);
    ASSERT_NEAR(loop.plant.state.position.y(), 0.0, 0.03);
    loop.active[X] = loop.active[Y] = false;
    loop.held[X] = loop.held[Y] = true;
    loop.run(12.0);
    EXPECT_NEAR(loop.plant.state.position.y(), 0.0, 0.15);
}

TEST(ClosedLoop, LosesTheDvlInAFastStartWithoutBeingPushedBack) {
    // While the thrusters saturate: whatever the integrators then have is held until the DVL is back.
    ClosedLoop loop;
    loop.settings.power_limit = 0.3;
    loop.limits.horizontal = {0.55, 0.3, 1.5};
    loop.go(0.0, 0.0, -1.0);
    loop.run(15.0);
    loop.go(5.0, 0.0, -1.0);
    loop.run(2.5);
    loop.active[X] = loop.active[Y] = false;
    loop.held[X] = loop.held[Y] = true;
    loop.limits.translation_leash = 10.0;
    loop.run(20.0);
    EXPECT_GT(loop.plant.state.position.x(), 3.5);
    loop.run(20.0);
    EXPECT_LT(loop.plant.state.linear_velocity.norm(), 0.01);
}

TEST(ClosedLoop, UnmodelledDragDoesNotCarryItPastTheTarget) {
    // Twice the drag the controller expects, at transit speed.
    ClosedLoop loop;
    loop.limits.horizontal = {0.55, 0.3, 1.5};
    loop.plant.truth.quadratic_drag = 2.0 * nominal_model().quadratic_drag;
    loop.plant.truth.linear_drag = 2.0 * nominal_model().linear_drag;
    loop.go(0.0, 0.0, -1.0);
    loop.run(15.0);
    loop.go(5.0, 0.0, -1.0);
    EXPECT_LT(loop.most(25.0, [&] { return loop.plant.state.position.x(); }), 5.05);
    EXPECT_NEAR(loop.plant.state.position.x(), 5.0, 0.02);
}

TEST(MotionController, OnlyGivesUpWhatTheIntegratorAddedToACommandOutOfReach) {
    MotionController controller;
    controller.set_model(nominal_model());
    controller.set_gains(nominal_gains());
    const std::array<bool, NUM_DOF> all{true, true, true, true, true, true};
    const auto step = [&](const ControlReference& reference, double produced) {
        const Vector6d command = controller.update(VehicleState{}, reference, all, 0.02);
        controller.achieved(produced * command, 0.02);
    };
    // Half of what a fast start needs: nothing the integrator had a part in.
    ControlReference start;
    start.acceleration[X] = 1.0;
    for (int k = 0; k < 50; ++k) {
        step(start, 0.5);
    }
    EXPECT_NEAR(controller.integral()[X], 0.0, 1e-9);
    // Held off its place, it learns; and unlearns once the thrusters no longer follow, but no further than that.
    ControlReference away;
    away.position[X] = 0.1;
    for (int k = 0; k < 100; ++k) {
        step(away, 1.0);
    }
    const double learnt = controller.integral()[X];
    EXPECT_GT(learnt, 0.1);
    for (int k = 0; k < 400; ++k) {
        step(away, 0.0);
        ASSERT_GE(controller.integral()[X], 0.0);
    }
    EXPECT_LT(controller.integral()[X], 0.2 * learnt);
}

TEST(ClosedLoop, PoseResetKeepsHoldingAgainstACurrent) {
    // Held at yaw 90° against a world-x current until the integrators carry it, then re-zeroed as reset_pose does.
    // The world-frame integral must turn with the frame, or it pushes against a current no longer there.
    std::array<double, 2> drift{};
    for (const bool rotate : {false, true}) {
        ClosedLoop loop;
        loop.plant.external_force_world = {8.0, 0.0, 0.0};
        loop.go(0.0, 0.0, -1.0, 90.0 * DEG);
        loop.run(40.0);

        const double yaw = loop.plant.pose()[YAW];
        const Eigen::AngleAxisd turn(-yaw, Eigen::Vector3d::UnitZ());
        loop.plant.state.position = {0.0, 0.0, loop.plant.state.position.z()};
        loop.plant.state.orientation = turn * loop.plant.state.orientation;
        loop.plant.external_force_world = turn * loop.plant.external_force_world;
        loop.generator.reset(loop.plant.pose());
        if (rotate) {
            loop.controller.rotate_world(-yaw);
        }

        drift[rotate] = loop.most(20.0, [&] { return loop.plant.state.position.head<2>().norm(); });
        EXPECT_LT(std::fabs(loop.plant.pose()[YAW]), 1.0 * DEG) << "rotate " << rotate;
    }
    EXPECT_LT(drift[1], 0.03);
    EXPECT_GT(drift[0], 3.0 * drift[1]);  // the test can tell the difference
}
