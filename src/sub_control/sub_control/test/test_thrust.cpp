// How a wrench becomes eight thruster commands, for any wrench and any thrusters left.

#include "sub_control/allocator.hpp"
#include "sub_control/utils.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <random>

#include "hull.hpp"

using namespace sub_control;

namespace {

constexpr std::array<int, NUM_DOF> PRIORITY{Z, YAW, PITCH, X, Y, ROLL};
const Eigen::Vector3d CENTER_OF_GRAVITY{0.0, 0.0, 0.08};

ThrusterAllocator marlin() { return {marlin_thrusters(), CENTER_OF_GRAVITY}; }

ThrusterSettings marlin_settings() {
    ThrusterSettings settings;
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        settings.reversed[t] = marlin_thrusters()[t].reversed;
    }
    settings.axis_weights << 1, 1, 100, 450, 450, 10;
    settings.current_limit = 1e9;
    return settings;
}

ThrusterOutput drive(const Vector6d& wrench, const ThrusterSettings& settings) {
    return drive_thrusters(marlin(), wrench, settings, {}, 0.02);
}

// What the thrusters do to the hull, worked out thruster by thruster.
Vector6d wrench_of(const ThrusterArray& command) {
    Vector6d wrench = Vector6d::Zero();
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        const ThrusterGeometry thruster = marlin_thrusters()[t];
        const Eigen::Vector3d force = thruster_force(command[t], thruster.reversed) * thruster.direction;
        wrench.head<3>() += force;
        wrench.tail<3>() += (thruster.position - CENTER_OF_GRAVITY).cross(force);
    }
    return wrench;
}

}  // namespace

TEST(Thrust, WhatTheThrustersThatAreLeftCanDoIsDoneExactly) {
    std::mt19937 random(1);
    std::uniform_real_distribution<double> command(-0.7, 0.7);
    std::uniform_int_distribution<int> any(0, NUM_THRUSTERS - 1);
    for (int k = 0; k < 300; ++k) {
        ThrusterSettings settings = marlin_settings();
        ThrusterArray some{};
        std::ranges::generate(some, [&] { return command(random); });
        if (k % 3 != 0) {
            const int dead = any(random);
            settings.health[dead] = some[dead] = 0.0;
        }
        const Vector6d wrench = wrench_of(some);
        const ThrusterOutput out = drive(wrench, settings);
        for (int t = 0; t < NUM_THRUSTERS; ++t) {
            ASSERT_TRUE(settings.health[t] > 0.0 || out.command[t] == 0.0) << t;
        }
        // To within the curve's deadband, in which a thruster gives nothing.
        EXPECT_LT((wrench_of(out.command) - wrench).cwiseAbs().maxCoeff(), 0.35) << wrench.transpose();
        EXPECT_LT((out.achieved - wrench_of(out.command)).cwiseAbs().maxCoeff(), 1e-6);
    }
}

TEST(Thrust, OutOfReachItGivesUpSurgeThenHeadingAndNeverDepthOrLevel) {
    const Vector6d wrench{{300, 0, 60, 0, 0, 10}};
    ThrusterSettings weak = marlin_settings();
    weak.current_limit = 30.0;
    for (const ThrusterSettings& settings : {marlin_settings(), weak}) {
        const ThrusterOutput out = drive(wrench, settings);
        const auto given_up = [&](Axis axis) { return 1.0 - out.achieved[axis] / wrench[axis]; };
        EXPECT_GT(given_up(X), 0.3);
        EXPECT_LT(given_up(X), 0.95);
        EXPECT_LT(given_up(YAW), 0.8 * given_up(X));
        EXPECT_LT(given_up(Z), 0.05);
        EXPECT_NEAR(out.achieved[ROLL], 0.0, 0.3);
        EXPECT_NEAR(out.achieved[PITCH], 0.0, 0.3);
    }
    // The other way round: verticals at their limit do not drive it off sideways for the little roll there is in that.
    ThrusterSettings low = marlin_settings();
    low.power_limit = 0.6;
    const ThrusterOutput rolled = drive(Vector6d{{0, 0, -20.8, 40, 0, 0}}, low);
    EXPECT_LT(rolled.achieved.head<2>().norm(), 0.7);
}

TEST(Thrust, UsesTheCurrentItMayAndNoMore) {
    for (const double limit : {60.0, 25.0, 3.0, 0.0}) {
        ThrusterSettings settings = marlin_settings();
        settings.current_limit = limit;
        for (const Vector6d& wrench : {Vector6d{{500, 0, 0, 0, 0, 0}}, Vector6d{{0, 0, 500, 0, 0, 0}},
                                       Vector6d{{-300, 300, -200, 20, -20, 60}}}) {
            const ThrusterOutput out = drive(wrench, settings);
            EXPECT_TRUE(out.current_limited);
            EXPECT_LE(out.current, limit + 1e-9);
            EXPECT_GE(out.current, 0.97 * limit);
        }
    }
}

TEST(Thrust, OnlyTwoFailuresInOneGroupCostAnAxisAndNeverDepthOrHeading) {
    for (int i = 0; i < NUM_THRUSTERS; ++i) {
        for (int j = i; j < NUM_THRUSTERS; ++j) {
            std::array<bool, NUM_THRUSTERS> usable;
            usable.fill(true);
            usable[i] = usable[j] = false;
            const bool same = i != j && i / 4 == j / 4;  // both vertical, or both horizontal
            const AxisFlags kept = marlin().controllable_axes(usable, PRIORITY);
            EXPECT_EQ(std::ranges::count(kept, true), same ? NUM_DOF - 1 : NUM_DOF) << i << "," << j;
            EXPECT_TRUE(kept[Z] && kept[YAW]) << i << "," << j;
            // Two horizontals at opposite corners only push along one diagonal.
            const bool diagonal = (i == 4 && j == 7) || (i == 5 && j == 6);
            EXPECT_EQ(marlin().moves_straight(usable), !diagonal) << i << "," << j;
        }
    }
}

TEST(Thrust, NoNumberTurnsAThrusterOffAndNotFullOn) {
    Vector6d broken{{15, 5, 30, 0, 0, 3}};
    broken[YAW] = NAN;
    EXPECT_EQ(drive(broken, marlin_settings()).command, ThrusterArray{});
    ThrusterSettings settings = marlin_settings();
    settings.health[2] = NAN;
    EXPECT_EQ(drive(Vector6d{{15, 5, 30, 0, 0, 3}}, settings).command[2], 0.0);
}

TEST(Thrust, TheCurveIsTheT200sForEitherHandAndVoltage) {
    // Blue Robotics' data at 16 V: 5.25 kgf ahead, 4.1 astern.
    EXPECT_NEAR(thruster_force(1.0, false), 51.5, 0.5);
    EXPECT_NEAR(thruster_force(-1.0, false), -40.2, 0.5);
    EXPECT_NEAR(thruster_current(1.0, false), 31.2, 0.1);  // at 20 V
    for (double force = -39.0; force <= 51.0; force += 0.5) {
        for (const bool reversed : {false, true}) {
            EXPECT_NEAR(thruster_force(thruster_command(force, reversed), reversed), force, 0.05) << reversed;
        }
        // A left-hand propeller is a right-hand one spun the other way.
        EXPECT_NEAR(thruster_command(force, true), -thruster_command(force, false), 1e-12);
    }
    const double at_16 = thruster_force(0.6, false);
    set_thruster_voltage(12.0);
    EXPECT_LT(thruster_force(0.6, false), 0.8 * at_16);
    set_thruster_voltage(DEFAULT_THRUSTER_VOLTAGE);
}
