#include "sub_control/reference_generator.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

namespace {

constexpr double DT = 0.02;

// Follows the reference exactly, as a perfect vehicle would.
struct Tracker {
    ReferenceGenerator generator;
    ReferenceLimits limits;
    double time{0.0};

    Tracker() { generator.reset(Vector6d::Zero()); }

    void run(double seconds) {
        for (int k = 0; k < static_cast<int>(std::round(seconds / DT)); ++k) {
            generator.update(time, DT, generator.position(), limits);
            time += DT;
        }
    }
};

MotionCommand only(int axis, AxisMode mode, double value) {
    MotionCommand c;
    c.mode[axis] = mode;
    (mode == AxisMode::VELOCITY ? c.velocity : c.position)[axis] = value;
    return c;
}

}  // namespace

TEST(MotionCommand, StandingStillAsksForNothing) {
    // A mission's last words: hold where you are, level.
    MotionCommand stop;
    stop.mode = {AxisMode::HOLD,     AxisMode::HOLD,     AxisMode::HOLD,
                 AxisMode::POSITION, AxisMode::POSITION, AxisMode::HOLD};
    EXPECT_FALSE(stop.asks_for_motion());
    EXPECT_FALSE(MotionCommand{}.asks_for_motion());
    // A joystick at rest.
    EXPECT_FALSE(only(X, AxisMode::VELOCITY, 0.0).asks_for_motion());

    EXPECT_TRUE(only(X, AxisMode::VELOCITY, -0.2).asks_for_motion());
    // Even to where it is.
    EXPECT_TRUE(only(Z, AxisMode::POSITION, 0.0).asks_for_motion());
    EXPECT_TRUE(only(PITCH, AxisMode::POSITION, 0.3).asks_for_motion());
    MotionCommand push;
    push.mode[YAW] = AxisMode::EFFORT;
    EXPECT_FALSE(push.asks_for_motion());
    push.effort[YAW] = 3.0;
    EXPECT_TRUE(push.asks_for_motion());
}

TEST(MotionCommand, OnlyNoEffortOnAnyAxisLetsGo) {
    MotionCommand limp;
    limp.mode.fill(AxisMode::EFFORT);
    EXPECT_TRUE(limp.lets_go());
    EXPECT_FALSE(limp.asks_for_motion());
    // Pushed up at the surface, or one axis still held.
    MotionCommand up = limp;
    up.effort[Z] = 50.0;
    EXPECT_FALSE(up.lets_go());
    MotionCommand turned = limp;
    turned.mode[YAW] = AxisMode::KEEP;
    EXPECT_FALSE(turned.lets_go());
    EXPECT_FALSE(MotionCommand{}.lets_go());
}

TEST(ReferenceGenerator, ResetHoldsPoseAndLevels) {
    ReferenceGenerator g;
    Vector6d pose;
    pose << 1, 2, -0.5, 0.1, -0.1, 2.0;
    g.reset(pose);
    for (int axis = 0; axis < NUM_DOF; ++axis) {
        EXPECT_EQ(g.mode(axis), AxisMode::POSITION);
    }
    EXPECT_DOUBLE_EQ(g.target()[ROLL], 0.0);
    EXPECT_DOUBLE_EQ(g.target()[PITCH], 0.0);
    EXPECT_DOUBLE_EQ(g.target()[YAW], 2.0);
    EXPECT_TRUE(g.position().isApprox(pose));
}

TEST(ReferenceGenerator, XAndYMustShareAMode) {
    ReferenceGenerator g;
    g.reset(Vector6d::Zero());
    EXPECT_NE(g.apply(only(X, AxisMode::VELOCITY, 0.3), Vector6d::Zero(), NAN), "");
    MotionCommand both = only(X, AxisMode::VELOCITY, 0.3);
    both.mode[Y] = AxisMode::VELOCITY;
    EXPECT_EQ(g.apply(both, Vector6d::Zero(), NAN), "");
}

TEST(ReferenceGenerator, KeepLeavesOtherAxesAlone) {
    Tracker t;
    t.generator.apply(only(Z, AxisMode::POSITION, -1.0), Vector6d::Zero(), NAN);
    MotionCommand surge;
    surge.mode[X] = surge.mode[Y] = AxisMode::VELOCITY;
    surge.velocity[X] = 0.3;
    t.generator.apply(surge, Vector6d::Zero(), NAN);
    t.run(20.0);
    EXPECT_EQ(t.generator.mode(Z), AxisMode::POSITION);
    EXPECT_NEAR(t.generator.position()[Z], -1.0, 1e-3);
    EXPECT_NEAR(t.generator.velocity()[X], 0.3, 1e-3);
}

TEST(ReferenceGenerator, HeadingFrameVelocityFollowsYaw) {
    Tracker t;
    t.generator.apply(only(YAW, AxisMode::POSITION, std::numbers::pi / 2), Vector6d::Zero(), NAN);
    t.run(10.0);
    MotionCommand surge;
    surge.mode[X] = surge.mode[Y] = AxisMode::VELOCITY;
    surge.velocity[X] = 0.3;
    t.generator.apply(surge, t.generator.position(), NAN);
    t.run(10.0);
    EXPECT_NEAR(t.generator.velocity()[X], 0.0, 1e-3);
    EXPECT_NEAR(t.generator.velocity()[Y], 0.3, 1e-3);
}

TEST(ReferenceGenerator, VelocityTimesOutIntoAHold) {
    Tracker t;
    MotionCommand c = only(Z, AxisMode::VELOCITY, -0.2);
    c.expires = 2.0;
    t.generator.apply(c, Vector6d::Zero(), NAN);
    t.run(1.9);
    EXPECT_EQ(t.generator.mode(Z), AxisMode::VELOCITY);
    t.run(6.0);
    EXPECT_EQ(t.generator.mode(Z), AxisMode::POSITION);  // stopped and latched
    EXPECT_NEAR(t.generator.velocity()[Z], 0.0, 0.02);
    const double latched = t.generator.target()[Z];
    t.run(5.0);
    EXPECT_NEAR(t.generator.position()[Z], latched, 1e-3);
}

TEST(ReferenceGenerator, HoldStopsSmoothlyThenHoldsThere) {
    Tracker t;
    MotionCommand surge;
    surge.mode[X] = surge.mode[Y] = AxisMode::VELOCITY;
    surge.velocity[X] = 0.4;
    t.generator.apply(surge, Vector6d::Zero(), NAN);
    t.run(8.0);
    MotionCommand hold;
    hold.mode[X] = hold.mode[Y] = AxisMode::HOLD;
    t.generator.apply(hold, t.generator.position(), NAN);
    double previous = t.generator.position()[X];
    for (int k = 0; k < 600; ++k) {
        t.run(DT);
        EXPECT_GE(t.generator.position()[X], previous - 1e-9);  // never pulls back
        previous = t.generator.position()[X];
    }
    EXPECT_EQ(t.generator.mode(X), AxisMode::POSITION);
    EXPECT_NEAR(t.generator.target()[X], t.generator.position()[X], 1e-3);
}

TEST(ReferenceGenerator, YawTakesTheShortWayAcrossTheWrap) {
    ReferenceGenerator g;
    Vector6d pose = Vector6d::Zero();
    pose[YAW] = 3.0;
    g.reset(pose);
    g.apply(only(YAW, AxisMode::POSITION, -3.0), pose, NAN);
    ReferenceLimits limits;
    double time = 0.0;
    for (int k = 0; k < 1000; ++k) {
        g.update(time, DT, g.position(), limits);
        time += DT;
        EXPECT_GE(g.velocity()[YAW], -1e-6);  // only ever turns positive
    }
    EXPECT_NEAR(wrap_angle(g.position()[YAW] - (-3.0)), 0.0, 1e-3);
    EXPECT_NEAR(g.position()[YAW], 2 * std::numbers::pi - 3.0, 1e-3);  // continuous, not wrapped
}

TEST(ReferenceGenerator, LeashKeepsReferenceNearAStuckVehicle) {
    ReferenceGenerator g;
    g.reset(Vector6d::Zero());
    g.apply(only(Z, AxisMode::POSITION, -5.0), Vector6d::Zero(), NAN);
    ReferenceLimits limits;
    for (int k = 0; k < 2000; ++k) {
        g.update(k * DT, DT, Vector6d::Zero(), limits);  // the vehicle never moves
        EXPECT_LE(std::fabs(g.position()[Z]), limits.translation_leash + 1e-9);
    }
}

TEST(ReferenceGenerator, AltitudeRebasesWithoutAJump) {
    Tracker t;
    t.generator.apply(only(Z, AxisMode::POSITION, -1.0), Vector6d::Zero(), NAN);
    t.run(15.0);
    MotionCommand c = only(Z, AxisMode::POSITION, 1.5);
    c.altitude = true;
    EXPECT_NE(t.generator.apply(c, t.generator.position(), NAN), "");  // no altitude, no altitude hold
    EXPECT_EQ(t.generator.apply(c, t.generator.position(), 2.0), "");
    EXPECT_TRUE(t.generator.altitude());
    EXPECT_NEAR(t.generator.position()[Z], 2.0, 1e-9);  // now in altitude coordinates, where the vehicle is
    t.run(15.0);
    EXPECT_NEAR(t.generator.position()[Z], 1.5, 1e-3);
    t.generator.drop_altitude(-1.4);
    EXPECT_FALSE(t.generator.altitude());
    EXPECT_NEAR(t.generator.position()[Z], -1.4, 1e-9);
    EXPECT_EQ(t.generator.mode(Z), AxisMode::HOLD);
}

TEST(ReferenceGenerator, AltitudeBelowTheBottomIsRejected) {
    ReferenceGenerator g;
    g.reset(Vector6d::Zero());
    MotionCommand c = only(Z, AxisMode::POSITION, -0.5);
    c.altitude = true;
    EXPECT_NE(g.apply(c, Vector6d::Zero(), 2.0), "");
    EXPECT_FALSE(g.altitude());
    EXPECT_DOUBLE_EQ(g.target()[Z], 0.0);
    c.altitude = false;  // as a depth it is fine
    EXPECT_EQ(g.apply(c, Vector6d::Zero(), 2.0), "");
}

TEST(ReferenceGenerator, PassiveAxisFollowsTheVehicleAndResumesTheTarget) {
    ReferenceGenerator g;
    g.reset(Vector6d::Zero());
    MotionCommand c;
    c.mode[X] = c.mode[Y] = AxisMode::POSITION;
    c.position[X] = 4.0;
    g.apply(c, Vector6d::Zero(), NAN);
    ReferenceLimits limits;
    g.set_passive(X, true);
    g.set_passive(Y, true);
    Vector6d drifting = Vector6d::Zero();
    drifting[X] = 0.7;
    g.update(0.0, DT, drifting, limits);
    EXPECT_NEAR(g.position()[X], 0.7, 1e-12);
    EXPECT_NEAR(g.velocity()[X], 0.0, 1e-12);
    g.set_passive(X, false);
    g.set_passive(Y, false);
    for (int k = 0; k < 3000; ++k) {
        g.update(k * DT, DT, g.position(), limits);
    }
    EXPECT_NEAR(g.position()[X], 4.0, 1e-3);
}

TEST(ReferenceGenerator, SpeedScalesTheAxesItsCommandNames) {
    Tracker t;
    MotionCommand slow = only(Z, AxisMode::POSITION, -10.0);
    slow.speed = 0.25;
    t.generator.apply(slow, Vector6d::Zero(), NAN);
    t.generator.apply(only(YAW, AxisMode::VELOCITY, 10.0), Vector6d::Zero(), NAN);
    t.run(8.0);
    EXPECT_NEAR(t.generator.velocity()[Z], -0.25 * t.limits.vertical.max_velocity, 1e-3);
    EXPECT_NEAR(t.generator.velocity()[YAW], t.limits.yaw.max_velocity, 1e-3);
    // The next command for the axis sets it again.
    t.generator.apply(only(Z, AxisMode::POSITION, -10.0), t.generator.position(), NAN);
    t.run(4.0);
    EXPECT_NEAR(t.generator.velocity()[Z], -t.limits.vertical.max_velocity, 1e-3);
}

TEST(ReferenceGenerator, RestartKeepsTheTargetsAndDoesNotUnwindATurn) {
    Tracker t;
    // One and a quarter turns round, then 1 m to go.
    t.generator.apply(only(YAW, AxisMode::VELOCITY, 0.5), Vector6d::Zero(), NAN);
    t.run(16.0);
    const double turned = t.generator.position()[YAW];
    ASSERT_GT(turned, 2.0 * std::numbers::pi);
    MotionCommand go = only(YAW, AxisMode::POSITION, turned);
    go.mode[X] = go.mode[Y] = AxisMode::POSITION;
    go.position[X] = 1.0;
    t.generator.apply(go, t.generator.position(), NAN);
    const Vector6d target = t.generator.target();

    // Drifted while the thrusters were off, with the yaw as the estimate has it: wrapped.
    Vector6d pose = Vector6d::Zero();
    pose[Y] = 0.3;
    pose[YAW] = std::remainder(turned + 0.2, 2.0 * std::numbers::pi);
    t.generator.restart(pose);
    EXPECT_TRUE(t.generator.target().isApprox(target, 1e-12));
    EXPECT_NEAR(t.generator.position()[Y], 0.3, 1e-12);
    EXPECT_EQ(t.generator.velocity().norm(), 0.0);
    EXPECT_NEAR(t.generator.position()[YAW], turned + 0.2, 1e-9);
    t.run(15.0);
    EXPECT_NEAR(t.generator.position()[YAW], target[YAW], 1e-3);
    EXPECT_NEAR(t.generator.position()[X], 1.0, 1e-2);
}

TEST(ReferenceGenerator, ResetAfterATurnHoldsWhereItIs) {
    Tracker t;
    t.generator.apply(only(YAW, AxisMode::VELOCITY, 0.5), Vector6d::Zero(), NAN);
    t.run(16.0);
    Vector6d pose = Vector6d::Zero();
    pose[YAW] = 1.0;
    t.generator.reset(pose);
    t.run(3.0);
    EXPECT_NEAR(t.generator.position()[YAW], 1.0, 1e-9);
}

TEST(ReferenceGenerator, ZStopsBelowTheSurfaceUnlessSurfacing) {
    Tracker t;
    t.limits.z_max = -0.45;
    // From afloat, whatever it was asked, it goes down to where it may be.
    t.run(10.0);
    EXPECT_NEAR(t.generator.position()[Z], -0.45, 1e-3);
    EXPECT_NEAR(t.generator.target()[Z], -0.45, 1e-12);
    t.generator.apply(only(Z, AxisMode::POSITION, -1.5), t.generator.position(), NAN);
    t.run(15.0);
    // By position, by velocity and by a hold on the way up.
    for (const auto& up : {only(Z, AxisMode::POSITION, 0.0), only(Z, AxisMode::VELOCITY, 0.3)}) {
        t.generator.apply(up, t.generator.position(), NAN);
        for (int k = 0; k < 15; ++k) {
            t.run(1.0);
            EXPECT_LT(t.generator.position()[Z], -0.45 + 1e-3);
        }
        EXPECT_NEAR(t.generator.position()[Z], -0.45, 1e-2);
        t.generator.apply(only(Z, AxisMode::POSITION, -1.5), t.generator.position(), NAN);
        t.run(4.0);
    }
    t.generator.apply(only(Z, AxisMode::HOLD, 0.0), t.generator.position(), NAN);
    t.run(5.0);
    MotionCommand surface = only(Z, AxisMode::POSITION, -0.1);
    surface.surfacing = true;
    t.generator.apply(surface, t.generator.position(), NAN);
    // A turn at the surface leaves z, and its permission, alone.
    t.generator.apply(only(YAW, AxisMode::POSITION, 1.0), t.generator.position(), NAN);
    t.run(15.0);
    EXPECT_NEAR(t.generator.position()[Z], -0.1, 1e-3);
    t.generator.apply(only(Z, AxisMode::HOLD, 0.0), t.generator.position(), NAN);
    t.run(10.0);
    EXPECT_NEAR(t.generator.position()[Z], -0.45, 1e-2);
}

TEST(ReferenceGenerator, VelocityWithinTheLimitsMovesAsWithoutThem) {
    Tracker bounded;
    Tracker free;
    bounded.limits.z_max = 100.0;
    for (Tracker* t : {&bounded, &free}) {
        t->generator.apply(only(Z, AxisMode::VELOCITY, 0.2), Vector6d::Zero(), NAN);
        t->run(5.0);
    }
    EXPECT_NEAR(bounded.generator.position()[Z], free.generator.position()[Z], 1e-6);
    EXPECT_NEAR(bounded.generator.velocity()[Z], 0.2, 1e-3);
}

TEST(ReferenceGenerator, PitchStaysClearOfTheSingularity) {
    Tracker t;
    EXPECT_NE(t.generator.apply(only(PITCH, AxisMode::POSITION, 1.5), Vector6d::Zero(), NAN), "");
    EXPECT_NE(t.generator.apply(only(PITCH, AxisMode::POSITION, -std::numbers::pi), Vector6d::Zero(), NAN), "");
    EXPECT_EQ(t.generator.apply(only(PITCH, AxisMode::POSITION, 1.3), Vector6d::Zero(), NAN), "");
    t.generator.apply(only(PITCH, AxisMode::VELOCITY, -0.5), Vector6d::Zero(), NAN);
    t.run(20.0);
    EXPECT_NEAR(t.generator.position()[PITCH], -MAX_PITCH, 1e-2);
    // Roll has no such limit.
    EXPECT_EQ(t.generator.apply(only(ROLL, AxisMode::POSITION, std::numbers::pi), Vector6d::Zero(), NAN), "");
}

TEST(ReferenceGenerator, FeedbackReturnsWhereTheVehicleIsNow) {
    ReferenceGenerator g;
    g.reset(Vector6d::Zero());
    MotionCommand c;
    c.mode[X] = c.mode[Y] = AxisMode::POSITION;
    c.position[X] = 4.0;
    g.apply(c, Vector6d::Zero(), NAN);
    ReferenceLimits limits;
    Vector6d pose = Vector6d::Zero();
    g.set_passive(X, true);
    g.set_passive(Y, true);
    g.update(0.0, DT, pose, limits);
    // The DVL is back, and with it the estimate moves.
    pose[X] = 0.4;
    pose[Y] = -0.2;
    g.set_passive(X, false);
    g.set_passive(Y, false);
    g.update(DT, DT, pose, limits);
    EXPECT_NEAR(g.position()[X], 0.4, 1e-3);
    EXPECT_NEAR(g.position()[Y], -0.2, 1e-3);
    EXPECT_LT(g.velocity().norm(), 0.02);
}
