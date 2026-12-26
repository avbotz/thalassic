#include "vehicle_fixture.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <initializer_list>

namespace {

ThrusterAllocator marlin() { return ThrusterAllocator(marlin_thrusters(), nominal_model().center_of_gravity); }

std::array<bool, NUM_THRUSTERS> usable_without(std::initializer_list<int> failed) {
    std::array<bool, NUM_THRUSTERS> usable;
    usable.fill(true);
    for (const int t : failed) {
        usable[t] = false;
    }
    return usable;
}

constexpr std::array<int, NUM_DOF> PRIORITY{Z, YAW, PITCH, X, Y, ROLL};

int count(const AxisFlags& flags) { return static_cast<int>(std::count(flags.begin(), flags.end(), true)); }

}  // namespace

TEST(Allocator, SaturatedVerticalsLeaveTheHorizontalsAlone) {
    // Their few millimetres or centimetres of lever would buy a little roll at the price of driving off sideways.
    ThrusterSettings settings = marlin_settings();
    settings.power_limit = 0.6;
    for (const double cg_height : {0.08, 0.06, 0.05, 0.03}) {
        const ThrusterAllocator allocator(marlin_thrusters(), {0.0, 0.0, cg_height});
        for (const auto& wrench : {Vector6d{{0, 0, -20.8, 40, 0, 0}}, Vector6d{{30, 0, -200, 3, 3, 0}}}) {
            const ThrusterOutput out = drive_thrusters(allocator, wrench, settings, {}, 0.02);
            EXPECT_TRUE(out.saturated[0] || out.saturated[1] || out.saturated[2] || out.saturated[3]);
            EXPECT_NEAR(out.achieved[X], wrench[X], 0.5) << cg_height;
            EXPECT_NEAR(out.achieved[Y], 0.0, 0.5) << cg_height;
            EXPECT_NEAR(out.achieved[YAW], 0.0, 0.1) << cg_height;
        }
    }
}

TEST(Allocator, TheVerticalsMakeUpForTheHorizontalsLever) {
    // The horizontals push 5 cm above this CG: 40 N of surge pitch it by 2 N m, which is not to be seen.
    const ThrusterAllocator allocator(marlin_thrusters(), {0.0, 0.0, 0.03});
    const ThrusterOutput out =
        drive_thrusters(allocator, Vector6d{{40, 20, -20, 0, 0, 0}}, marlin_settings(), {}, 0.02);
    EXPECT_NEAR(out.achieved[X], 40.0, 0.1);
    EXPECT_NEAR(out.achieved[Y], 20.0, 0.1);
    EXPECT_NEAR(out.achieved[ROLL], 0.0, 0.05);
    EXPECT_NEAR(out.achieved[PITCH], 0.0, 0.05);
}

TEST(Allocator, ReachableWrenchIsProducedExactly) {
    const ThrusterAllocator a = marlin();
    ThrusterArray lower;
    ThrusterArray upper;
    lower.fill(-30.0);
    upper.fill(30.0);
    const Vector6d wrench{{20, -10, 35, 2, -3, 5}};
    const ThrusterArray f = a.allocate(wrench, lower, upper, Vector6d::Ones());
    EXPECT_TRUE(a.wrench_from_forces(f).isApprox(wrench, 1e-6));
}

TEST(Allocator, OnlyTwoFailuresInOneGroupCostAnAxis) {
    const ThrusterAllocator a = marlin();
    for (int i = 0; i < NUM_THRUSTERS; ++i) {
        for (int j = i; j < NUM_THRUSTERS; ++j) {
            // Both verticals, or both horizontals
            const bool same = i != j && i / 4 == j / 4;
            const AxisFlags kept = a.controllable_axes(usable_without({i, j}), PRIORITY);
            EXPECT_EQ(count(kept), same ? NUM_DOF - 1 : NUM_DOF) << i << "," << j;
            EXPECT_TRUE(kept[Z] && kept[YAW]) << i << "," << j;
        }
    }
    // The one of the lowest priority: front verticals leave heave and pitch coupled, diagonal ones roll and pitch, and
    // the left horizontals surge and yaw.
    EXPECT_FALSE(a.controllable_axes(usable_without({0, 1}), PRIORITY)[PITCH]);
    EXPECT_FALSE(a.controllable_axes(usable_without({0, 3}), PRIORITY)[ROLL]);
    EXPECT_FALSE(a.controllable_axes(usable_without({4, 6}), PRIORITY)[X]);
}

TEST(Allocator, OnlyOppositeCornersPushAlongADiagonal) {
    const ThrusterAllocator a = marlin();
    for (int i = 0; i < NUM_THRUSTERS; ++i) {
        for (int j = i; j < NUM_THRUSTERS; ++j) {
            const bool diagonal = (i == 4 && j == 7) || (i == 5 && j == 6);
            EXPECT_EQ(a.moves_straight(usable_without({i, j})), !diagonal) << i << "," << j;
        }
    }
}

TEST(Allocator, TieredWeightsKeepDepthAndAttitudeWhenSurgeSaturates) {
    const ThrusterAllocator a = marlin();
    ThrusterArray lower;
    ThrusterArray upper;
    lower.fill(norm_to_force(-1.0));
    upper.fill(norm_to_force(1.0));
    const Vector6d demand{{180, 0, 60, 0, 0, 15}};  // more surge than four horizontals have
    const Vector6d kept = a.wrench_from_forces(a.allocate(demand, lower, upper, marlin_settings().axis_weights));
    EXPECT_NEAR(kept[Z], 60.0, 0.5);
    EXPECT_NEAR(kept[ROLL], 0.0, 0.2);
    EXPECT_NEAR(kept[PITCH], 0.0, 0.2);
    EXPECT_GT(kept[YAW], 0.85 * 15.0);
    EXPECT_NEAR(kept[Y], 0.0, 1.0);
}

TEST(Allocator, DriveThrustersHonoursHealthAndHandedness) {
    const ThrusterAllocator a = marlin();
    ThrusterSettings settings = marlin_settings();
    settings.health[0] = 0.0;
    settings.health[5] = 0.5;
    const Vector6d wrench{{15, 5, 30, 0, 0, 3}};
    const ThrusterOutput out = drive_thrusters(a, wrench, settings, {}, 0.02);

    EXPECT_EQ(out.command[0], 0.0);
    EXPECT_EQ(out.force[0], 0.0);
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        EXPECT_LE(std::fabs(out.command[t]), settings.power_limit + 1e-12);
        const double health = settings.health[t];
        EXPECT_NEAR(out.force[t], health * thruster_force(out.command[t], settings.reversed[t]), 1e-9);
    }
    EXPECT_TRUE(out.achieved.isApprox(wrench, 2e-2));
}

TEST(Allocator, DriveThrustersSlewLimits) {
    const ThrusterAllocator a = marlin();
    ThrusterSettings settings = marlin_settings();
    settings.max_command_rate = 2.0;
    const ThrusterOutput out = drive_thrusters(a, Vector6d{{0, 0, 60, 0, 0, 0}}, settings, {}, 0.02);
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        EXPECT_LE(std::fabs(out.command[t]), 0.04 + 1e-12);
    }
    EXPECT_LT(out.achieved[Z], 60.0);  // the shortfall is reported, not hidden
}

TEST(Allocator, SlewingDownStaysWithinALoweredPowerLimit) {
    const ThrusterAllocator a = marlin();
    ThrusterSettings settings = marlin_settings();
    settings.max_command_rate = 1.0;
    settings.power_limit = 0.2;  // just lowered
    ThrusterArray previous;
    previous.fill(0.6);
    const ThrusterOutput out = drive_thrusters(a, Vector6d::Zero(), settings, previous, 0.02);
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        // Capped at once, yet still slewing toward the 0 the wrench asks for.
        EXPECT_DOUBLE_EQ(out.command[t], settings.power_limit) << "thruster " << t;
    }
}

namespace {

double drawn(const ThrusterOutput& out) {
    double total = 0.0;
    for (int t = 0; t < NUM_THRUSTERS; ++t) {
        total += thruster_current(out.command[t], marlin_reversed()[t]);
    }
    return total;
}

}  // namespace

TEST(CurrentLimit, HoldsWhateverIsAsked) {
    const ThrusterAllocator a = marlin();
    for (const double limit : {60.0, 25.0, 3.0}) {
        ThrusterSettings settings = marlin_settings();
        settings.current_limit = limit;
        for (const auto& wrench : {Vector6d{{500, 0, 0, 0, 0, 0}}, Vector6d{{0, 0, 500, 0, 0, 0}},
                                   Vector6d{{-300, 300, -200, 20, -20, 60}}, Vector6d{{40, 0, 30, 0, 0, 5}}}) {
            const ThrusterOutput out = drive_thrusters(a, wrench, settings, {}, 0.02);
            EXPECT_NEAR(out.current, drawn(out), 1e-9);
            EXPECT_LE(out.current, limit + 1e-9) << wrench.transpose();
            // Uses what it may once it has to give something up.
            EXPECT_TRUE(!out.current_limited || out.current > 0.97 * limit) << wrench.transpose() << " " << out.current;
        }
    }
}

TEST(CurrentLimit, LeavesWhatFitsAlone) {
    const ThrusterAllocator a = marlin();
    ThrusterSettings settings = marlin_settings();
    const Vector6d wrench{{30, 0, 25, 0, 0, 4}};
    const ThrusterOutput limited = drive_thrusters(a, wrench, settings, {}, 0.02);
    settings.current_limit = 1e9;
    const ThrusterOutput free = drive_thrusters(a, wrench, settings, {}, 0.02);
    EXPECT_FALSE(limited.current_limited);
    EXPECT_EQ(limited.command, free.command);
}

TEST(CurrentLimit, GivesUpSurgeBeforeHeadingBeforeDepthAndAttitude) {
    const ThrusterAllocator a = marlin();
    ThrusterSettings settings = marlin_settings();
    settings.current_limit = 30.0;
    const Vector6d wrench{{150, 0, 60, 0, 0, 10}};
    const ThrusterOutput out = drive_thrusters(a, wrench, settings, {}, 0.02);
    EXPECT_TRUE(out.current_limited);
    EXPECT_NEAR(out.achieved[Z], 60.0, 2.0);
    EXPECT_NEAR(out.achieved[YAW], 10.0, 2.0);
    EXPECT_LT(out.achieved[X], 100.0);
    EXPECT_GT(out.achieved[X], 10.0);
}

TEST(CurrentLimit, ASaturatedDiveStaysLevel) {
    const Vector6d wrench{{0, 0, -250, 6, -6, 0}};
    const ThrusterOutput out = drive_thrusters(marlin(), wrench, marlin_settings(), {}, 0.02);
    EXPECT_TRUE(out.current_limited);
    EXPECT_LT(out.achieved[Z], -100.0);
    EXPECT_GT(out.achieved[ROLL], 0.0);
    EXPECT_LT(out.achieved[PITCH], 0.0);
}

TEST(CurrentLimit, ZeroStopsTheThrusters) {
    ThrusterSettings settings = marlin_settings();
    for (const double limit : {0.0, -5.0, static_cast<double>(NAN)}) {
        settings.current_limit = limit;
        const ThrusterOutput out = drive_thrusters(marlin(), Vector6d{{50, 0, 50, 0, 0, 0}}, settings, {}, 0.02);
        EXPECT_EQ(out.command, ThrusterArray{}) << limit;
        EXPECT_TRUE(out.current_limited);
    }
}

TEST(Allocator, NaNInputsTurnThrustersOffInsteadOfFullOn) {
    const ThrusterAllocator a = marlin();
    ThrusterSettings settings = marlin_settings();
    const Vector6d wrench{{15, 5, 30, 0, 0, 3}};

    Vector6d broken = wrench;
    broken[YAW] = NAN;
    ThrusterOutput out = drive_thrusters(a, broken, settings, {}, 0.02);
    EXPECT_EQ(out.command, ThrusterArray{});
    EXPECT_TRUE(out.achieved.allFinite());

    // A NaN health is a failed thruster, allocated around like one.
    settings.health[2] = NAN;
    out = drive_thrusters(a, wrench, settings, {}, 0.02);
    EXPECT_EQ(out.command[2], 0.0);
    EXPECT_EQ(out.force[2], 0.0);
    EXPECT_TRUE(out.achieved.isApprox(wrench, 2e-2));
}
