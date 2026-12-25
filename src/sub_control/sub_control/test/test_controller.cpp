#include "sub_control/safety.hpp"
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

TEST(ClosedLoop, HoldsStillAgainstModelError) {
    ClosedLoop loop;
    loop.run(30.0);
    const Vector6d pose = loop.plant.pose();
    EXPECT_LT(pose.head<3>().norm(), 0.03);
    EXPECT_LT(tilt(loop.plant), 1.0 * DEG);
    EXPECT_LT(std::fabs(pose[YAW]), 1.0 * DEG);
}

TEST(ClosedLoop, DepthStepSettlesWithoutOvershoot) {
    ClosedLoop loop;
    Vector6d goal = Vector6d::Zero();
    goal[Z] = -1.0;
    loop.apply(position_command(goal));
    double deepest = 0.0;
    for (int k = 0; k < 30 * 50; ++k) {
        loop.run(loop.dt);
        deepest = std::min(deepest, loop.plant.state.position.z());
    }
    EXPECT_NEAR(loop.plant.state.position.z(), -1.0, 0.02);
    EXPECT_GT(deepest, -1.05);
}

TEST(ClosedLoop, LongTransitStaysOnLineAndLevel) {
    ClosedLoop loop;
    loop.run(15.0);  // trim out first
    Vector6d goal = Vector6d::Zero();
    goal[X] = 4.0;
    goal[Y] = 1.0;
    goal[Z] = -0.5;
    loop.apply(position_command(goal));
    double worst_tilt = 0.0;
    for (int k = 0; k < 40 * 50; ++k) {
        loop.run(loop.dt);
        worst_tilt = std::max(worst_tilt, tilt(loop.plant));
    }
    EXPECT_LT((loop.plant.state.position - goal.head<3>()).norm(), 0.05);
    EXPECT_LT(worst_tilt, 3.0 * DEG);
}

TEST(ClosedLoop, HalfTurnStaysLevel) {
    ClosedLoop loop;
    loop.run(15.0);
    Vector6d goal = Vector6d::Zero();
    goal[YAW] = 3.0;
    loop.apply(position_command(goal));
    double worst_tilt = 0.0;
    for (int k = 0; k < 20 * 50; ++k) {
        loop.run(loop.dt);
        worst_tilt = std::max(worst_tilt, tilt(loop.plant));
    }
    EXPECT_NEAR(wrap_angle(loop.plant.pose()[YAW] - 3.0), 0.0, 1.0 * DEG);
    EXPECT_LT(worst_tilt, 3.0 * DEG);
    EXPECT_LT(loop.plant.state.position.norm(), 0.05);
}

TEST(ClosedLoop, SurgesAtSpeedWhileHoldingDepthAndHeading) {
    ClosedLoop loop;
    Vector6d goal = Vector6d::Zero();
    goal[Z] = -1.0;
    loop.apply(position_command(goal));
    loop.run(20.0);

    MotionCommand surge;
    surge.mode[X] = surge.mode[Y] = AxisMode::VELOCITY;
    surge.velocity[X] = 0.3;
    loop.apply(surge);
    loop.run(10.0);
    double worst_depth = 0.0;
    for (int k = 0; k < 10 * 50; ++k) {
        loop.run(loop.dt);
        worst_depth = std::max(worst_depth, std::fabs(loop.plant.state.position.z() + 1.0));
    }
    EXPECT_NEAR(loop.plant.state.linear_velocity.x(), 0.3, 0.02);
    EXPECT_LT(worst_depth, 0.05);
    EXPECT_LT(std::fabs(loop.plant.pose()[YAW]), 2.0 * DEG);
}

TEST(ClosedLoop, RidesThroughAnUndeclaredVerticalThrusterFailure) {
    ClosedLoop loop;
    Vector6d goal = Vector6d::Zero();
    goal[Z] = -1.0;
    loop.apply(position_command(goal));
    loop.run(20.0);
    loop.plant.effectiveness[0] = 0.0;  // dies; nobody tells the controller
    double worst_tilt = 0.0;
    for (int k = 0; k < 30 * 50; ++k) {
        loop.run(loop.dt);
        worst_tilt = std::max(worst_tilt, tilt(loop.plant));
    }
    // The integrators carry it while the allocator leans on the dead thruster; declaring it does better (below).
    EXPECT_NEAR(loop.plant.state.position.z(), -1.0, 0.05);
    EXPECT_LT(tilt(loop.plant), 3.0 * DEG);
    EXPECT_LT(worst_tilt, 10.0 * DEG);
}

TEST(ClosedLoop, DeclaredFailureIsAllocatedAround) {
    ClosedLoop loop;
    Vector6d goal = Vector6d::Zero();
    goal[Z] = -1.0;
    loop.apply(position_command(goal));
    loop.run(20.0);
    loop.plant.effectiveness[5] = 0.0;
    loop.settings.health[5] = 0.0;
    goal[X] = 2.0;
    goal[YAW] = 1.0;
    loop.apply(position_command(goal));
    loop.run(40.0);
    EXPECT_LT((loop.plant.state.position - goal.head<3>()).norm(), 0.05);
    EXPECT_NEAR(wrap_angle(loop.plant.pose()[YAW] - 1.0), 0.0, 2.0 * DEG);
    EXPECT_EQ(loop.last.command[5], 0.0);
}

TEST(ClosedLoop, KeepsDepthAfterLosingBothFrontVerticals) {
    ClosedLoop loop;
    Vector6d goal = Vector6d::Zero();
    goal[Z] = -1.0;
    loop.apply(position_command(goal));
    loop.run(20.0);
    for (const int t : {0, 1}) {
        loop.plant.effectiveness[t] = 0.0;
        loop.settings.health[t] = 0.0;
    }
    // What the node does on a health change: drop the axis that is gone.
    const AxisFlags controllable = loop.allocator.controllable_axes({false, false, true, true, true, true, true, true},
                                                                    {Z, YAW, PITCH, X, Y, ROLL});
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        if (!controllable[axis]) {
            loop.active[axis] = false;
            loop.settings.axis_weights[axis] = 1e-6;
        }
    }
    ASSERT_FALSE(loop.active[PITCH]);
    loop.run(30.0);
    EXPECT_NEAR(loop.plant.state.position.z(), -1.0, 0.1);
    EXPECT_LT(std::fabs(loop.plant.pose()[ROLL]), 3.0 * DEG);
}

TEST(ClosedLoop, StillGetsThereWithoutTheFrontHorizontals) {
    ClosedLoop loop;
    std::array<bool, NUM_THRUSTERS> usable;
    usable.fill(true);
    for (const int t : {4, 5}) {
        loop.plant.effectiveness[t] = 0.0;
        loop.settings.health[t] = 0.0;
        usable[t] = false;
    }
    const AxisFlags controllable = loop.allocator.controllable_axes(usable, {Z, YAW, PITCH, X, Y, ROLL});
    ASSERT_FALSE(controllable[Y]);
    const AxisRoles roles = axis_roles(true, false, true, controllable);
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        loop.generator.set_passive(axis, roles.follows[axis]);
        loop.active[axis] = roles.feedback[axis];
        if (!controllable[axis]) {
            loop.settings.axis_weights[axis] = 1e-6;
        }
    }
    Vector6d goal = Vector6d::Zero();
    goal[Z] = -1.0;
    goal[X] = 2.0;
    loop.apply(position_command(goal));
    loop.run(40.0);
    EXPECT_NEAR(loop.plant.state.position.x(), 2.0, 0.1);
    EXPECT_LT(std::fabs(loop.plant.pose()[YAW]), 5.0 * DEG);
}

TEST(ClosedLoop, DeadReckonsThroughALostDvl) {
    // Feedforward alone, with a model a pool session would give: it still gets most of the way and stops.
    ClosedLoop loop;
    Vector6d goal = Vector6d::Zero();
    goal[Z] = -1.0;
    loop.apply(position_command(goal));
    loop.run(15.0);
    goal[X] = 4.0;
    loop.apply(position_command(goal));
    loop.run(3.0);
    const AxisRoles roles = axis_roles(false, true, true, {true, true, true, true, true, true});
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        loop.generator.set_passive(axis, roles.follows[axis]);
        loop.active[axis] = roles.feedback[axis];
    }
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
    Vector6d goal = Vector6d::Zero();
    goal[Z] = -1.0;
    loop.apply(position_command(goal));
    loop.run(40.0);
    ASSERT_NEAR(loop.plant.state.position.y(), 0.0, 0.03);
    const AxisRoles roles = axis_roles(false, true, true, {true, true, true, true, true, true});
    loop.active = roles.feedback;
    loop.held = roles.holds;
    loop.run(12.0);
    EXPECT_NEAR(loop.plant.state.position.y(), 0.0, 0.15);
}

TEST(ClosedLoop, SentBackFromWhatHeldItItKeepsWhatItLearntOfTheCurrent) {
    // Else, if the DVL stays silent after the bump, nothing holds against the current any more.
    ClosedLoop loop;
    loop.plant.external_force_world = {0.0, 8.0, 0.0};
    Vector6d goal = Vector6d::Zero();
    goal[Z] = -1.0;
    loop.apply(position_command(goal));
    loop.run(40.0);
    const Vector6d learnt = loop.controller.integral();
    ASSERT_GT(std::fabs(learnt[Y]), 0.1);
    // A pole stops it 0.3 m short, which the thrusters could make up for: so they push more and more.
    goal[X] = 0.8;
    loop.apply(position_command(goal));
    for (int k = 0; k < 10 * 50; ++k) {
        loop.run(loop.dt);
        if (loop.plant.state.position.x() > 0.5) {
            loop.plant.state.position.x() = 0.5;
            loop.plant.state.linear_velocity.x() = 0.0;
        }
    }
    EXPECT_GT(loop.controller.integral()[X], learnt[X] + 0.1);
    loop.controller.restore_level_forces();
    EXPECT_NEAR(loop.controller.integral()[X], learnt[X], 0.03);
    EXPECT_NEAR(loop.controller.integral()[Y], learnt[Y], 0.03);
    // In a frame that has turned meanwhile, too.
    const Vector6d before = loop.controller.integral();
    loop.controller.rotate_world(0.5 * std::numbers::pi);
    const Vector6d turned = loop.controller.integral();
    ASSERT_GT((turned - before).head<2>().norm(), 0.1);
    loop.controller.restore_level_forces();
    EXPECT_LT((loop.controller.integral() - turned).head<2>().norm(), 1e-9);
}

TEST(ClosedLoop, WhatItGathersInAGentlePressIsNoCurrent) {
    // Something holds it 8 cm from where it should wait.
    ClosedLoop loop;
    Vector6d goal = Vector6d::Zero();
    goal[Z] = -1.0;
    loop.apply(position_command(goal));
    loop.run(30.0);
    goal[X] = 0.08;
    loop.apply(position_command(goal));
    for (int k = 0; k < 5 * 50; ++k) {
        loop.run(loop.dt);
        loop.plant.state.position.x() = std::min(loop.plant.state.position.x(), 0.0);
        loop.plant.state.linear_velocity.x() = std::min(loop.plant.state.linear_velocity.x(), 0.0);
    }
    ASSERT_GT(loop.controller.integral()[X], 0.05);
    loop.controller.restore_level_forces();
    EXPECT_LT(loop.controller.integral()[X], 0.02);
}

TEST(ClosedLoop, LosesTheDvlInAFastStartWithoutBeingPushedBack) {
    // While the thrusters saturate: whatever the integrators then have is held until the DVL is back. It once was
    // enough to go 12 m the wrong way.
    ClosedLoop loop;
    loop.settings.power_limit = 0.3;
    loop.limits.horizontal = {0.55, 0.3, 1.5};
    Vector6d goal = Vector6d::Zero();
    goal[Z] = -1.0;
    loop.apply(position_command(goal));
    loop.run(15.0);
    goal[X] = 5.0;
    loop.apply(position_command(goal));
    loop.run(2.5);
    const AxisRoles roles = axis_roles(false, true, true, {true, true, true, true, true, true});
    loop.active = roles.feedback;
    loop.held = roles.holds;
    loop.limits.translation_leash = 10.0;
    loop.run(20.0);
    EXPECT_GT(loop.plant.state.position.x(), 3.5);
    loop.run(20.0);
    EXPECT_LT(loop.plant.state.linear_velocity.norm(), 0.01);
}

TEST(ClosedLoop, UnmodelledDragDoesNotCarryItPastTheTarget) {
    // Twice the drag the controller expects, at transit speed. What the integrator gathered under way took it 15 cm
    // past.
    ClosedLoop loop;
    loop.limits.horizontal = {0.55, 0.3, 1.5};
    loop.plant.truth.quadratic_drag = 2.0 * nominal_model().quadratic_drag;
    loop.plant.truth.linear_drag = 2.0 * nominal_model().linear_drag;
    Vector6d goal = Vector6d::Zero();
    goal[Z] = -1.0;
    loop.apply(position_command(goal));
    loop.run(15.0);
    goal[X] = 5.0;
    loop.apply(position_command(goal));
    double furthest = 0.0;
    for (int k = 0; k < 25 * 50; ++k) {
        loop.run(loop.dt);
        furthest = std::max(furthest, loop.plant.state.position.x());
    }
    EXPECT_LT(furthest, 5.05);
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

TEST(ClosedLoop, SaturationDoesNotWindUp) {
    ClosedLoop loop;
    loop.settings.power_limit = 0.3;  // far less thrust than the trajectory asks for
    loop.limits.horizontal = {1.0, 0.5, 1.0};
    Vector6d goal = Vector6d::Zero();
    goal[X] = 6.0;
    loop.apply(position_command(goal));
    double furthest = 0.0;
    for (int k = 0; k < 90 * 50; ++k) {
        loop.run(loop.dt);
        furthest = std::max(furthest, loop.plant.state.position.x());
    }
    EXPECT_LT(furthest, 6.15);
    EXPECT_NEAR(loop.plant.state.position.x(), 6.0, 0.05);
}

TEST(ClosedLoop, DisturbanceObserverTakesOutABuoyancyStep) {
    for (const bool observer : {false, true}) {
        ClosedLoop loop;
        if (observer) {
            ControlGains gains = nominal_gains();
            gains.observer_bandwidth << 1.0, 1.0, 1.5, 0.0, 0.0, 1.0;
            gains.ki *= 0.2;
            loop.controller.set_gains(gains);
        }
        Vector6d goal = Vector6d::Zero();
        goal[Z] = -1.0;
        loop.apply(position_command(goal));
        loop.run(20.0);
        loop.plant.external_force_world = {0.0, 0.0, -15.0};  // picks up a 1.5 kg object
        double worst = 0.0;
        for (int k = 0; k < 20 * 50; ++k) {
            loop.run(loop.dt);
            worst = std::max(worst, std::fabs(loop.plant.state.position.z() + 1.0));
        }
        EXPECT_NEAR(loop.plant.state.position.z(), -1.0, 0.02) << "observer " << observer;
        EXPECT_LT(worst, 0.15) << "observer " << observer;
        if (observer) {
            // Everything the model leaves out: the step plus its own buoyancy error.
            const double expected = -15.0 + loop.plant.truth.net_buoyancy - nominal_model().net_buoyancy;
            EXPECT_NEAR(loop.controller.disturbance()[Z], expected, 1.0);
        }
    }
}

TEST(ClosedLoop, RetuningTheObserverKeepsItsEstimate) {
    ClosedLoop loop;
    ControlGains gains = nominal_gains();
    gains.observer_bandwidth << 1.0, 1.0, 1.5, 0.0, 0.0, 1.0;
    loop.controller.set_gains(gains);
    Vector6d goal = Vector6d::Zero();
    goal[Z] = -1.0;
    loop.apply(position_command(goal));
    loop.run(30.0);
    const double before = loop.controller.disturbance()[Z];
    ASSERT_GT(std::fabs(before), 5.0);  // the model's buoyancy error
    gains.observer_bandwidth[Z] = 3.0;
    loop.controller.set_gains(gains);
    loop.run(loop.dt);
    // A faster observer converges faster; it does not rescale what it has.
    EXPECT_NEAR(loop.controller.disturbance()[Z], before, 0.05 * std::fabs(before));
}

TEST(ClosedLoop, RetuningTheMassMidSurgeKeepsTheObserverEstimate) {
    ClosedLoop loop;
    ControlGains gains = nominal_gains();
    gains.observer_bandwidth << 1.0, 1.0, 1.5, 0.0, 0.0, 1.0;
    loop.controller.set_gains(gains);
    MotionCommand surge;
    surge.mode[X] = surge.mode[Y] = AxisMode::VELOCITY;
    surge.velocity[X] = 0.3;
    loop.apply(surge);
    loop.run(15.0);
    const double before = loop.controller.disturbance()[X];
    VehicleModel heavier = nominal_model();
    heavier.mass *= 1.5;  // a step of K dM v = 6.75 N if the observer's momentum is not rebased
    loop.controller.set_model(heavier);
    loop.run(loop.dt);
    EXPECT_NEAR(loop.controller.disturbance()[X], before, 0.5);
}

TEST(ClosedLoop, PoseResetKeepsHoldingAgainstACurrent) {
    // Held at yaw 90° against a world-x current until the integrators carry it, then re-zeroed as reset_pose does.
    // The world-frame integral must turn with the frame, or it pushes against a current no longer there.
    std::array<double, 2> drift{};
    for (const bool rotate : {false, true}) {
        ClosedLoop loop;
        loop.plant.external_force_world = {8.0, 0.0, 0.0};
        Vector6d goal = Vector6d::Zero();
        goal[Z] = -1.0;
        goal[YAW] = 90.0 * DEG;
        loop.apply(position_command(goal));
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

        for (int k = 0; k < 20 * 50; ++k) {
            loop.run(loop.dt);
            drift[rotate] = std::max(drift[rotate], loop.plant.state.position.head<2>().norm());
        }
        EXPECT_LT(std::fabs(loop.plant.pose()[YAW]), 1.0 * DEG) << "rotate " << rotate;
    }
    EXPECT_LT(drift[1], 0.03);
    EXPECT_GT(drift[0], 3.0 * drift[1]);  // the test can tell the difference
}
