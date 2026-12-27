// The odom frame moves in the middle of a run: the EKF restarts, somebody calls reset_pose, or sub_control itself
// crashes and comes back. The vehicle keeps doing what it did, and whoever keeps positions in odom is told how to carry
// them over.

#include "pool.hpp"

#include <chrono>
#include <thread>

class Interruptions : public Pool, public ::testing::WithParamInterface<std::string> {
   protected:
    // Until sub_control has the vehicle in the new frame.
    void strike() {
        const std::size_t before = resets.size();
        old_ = odom();
        if (GetParam() == "EkfRestart") {
            sensors.ekf = false;
            fly(0.3);
            start_ekf();
            sensors.ekf = true;
        } else if (GetParam() == "PoseReset") {
            ASSERT_TRUE(ask_for_pose_reset());
        } else {
            ASSERT_NO_FATAL_FAILURE(crash());
            fly(0.5);
            start_node();
        }
        ASSERT_TRUE(until([&] { return resets.size() > before; }));
        EXPECT_FALSE(resets.back().new_run);
        EXPECT_TRUE(armed);
    }
    Eigen::Isometry2d old_;
};

INSTANTIATE_TEST_SUITE_P(Any, Interruptions, ::testing::Values("EkfRestart", "PoseReset", "Crash"),
                         [](const auto& info) { return info.param; });

TEST_P(Interruptions, LeaveItWhereItIs) {
    release_at_depth(1.0);
    hull.current_force = {5.0, 0.0, 0.0};
    go({1.0, 0.5, -1.2, 1.0});
    fly(25.0);
    const Eigen::Vector3d there = hull.state.position;
    const double heading = hull.rpy().z();
    ASSERT_NO_FATAL_FAILURE(strike());
    EXPECT_LT(most(15.0, [&] { return (hull.state.position - there).norm(); }), 0.2);
    EXPECT_LT(std::fabs(wrap_angle(hull.rpy().z() - heading)), 3.0 * DEG);
    EXPECT_TRUE(pushing());
    EXPECT_FALSE(status.let_go);
    // The command's targets went with the frame, which it says; it takes the next.
    EXPECT_EQ(status.command_id, 0U);
    go({0.0, 0.0, -1.0, 0.0});
    fly(12.0);
    EXPECT_LT(distance({0.0, 0.0, -1.0, 0.0}), 0.05);
}

// Also in the middle of a turn, on the move.
TEST_P(Interruptions, SayWhereTheNewFrameLiesInTheOld) {
    release_at_depth(1.0);
    go({4.0, -2.0, -1.0, 3.0});
    fly(3.0);
    ASSERT_NO_FATAL_FAILURE(strike());
    const Eigen::Isometry2d really = old_.inverse() * odom();
    const auto& told = resets.back();
    EXPECT_LT((Eigen::Vector2d(told.x, told.y) - really.translation()).norm(), 0.1);
    EXPECT_LT(std::fabs(wrap_angle(told.yaw - yaw_of(really))), 3.0 * DEG);
    if (GetParam() != "Crash") {  // in which nothing moves
        // By this whoever keeps positions tells the old frame's from the new one's.
        EXPECT_NEAR(told.header.stamp.sec + 1e-9 * told.header.stamp.nanosec, odom_since(), 0.05);
    }
}

TEST_P(Interruptions, StartNothingThatWasNotRunning) {
    // Not told to do anything yet, then let go
    release();
    ASSERT_NO_FATAL_FAILURE(strike());
    EXPECT_TRUE(still(3.0));
    go({0.0, 0.0, -1.0, 0.0});
    fly(5.0);
    send(nothing());
    ASSERT_NO_FATAL_FAILURE(strike());
    EXPECT_TRUE(still(3.0));
    EXPECT_TRUE(status.let_go);
}

TEST_F(Pool, ACrashOnTheWayUpLeavesItToFloat) {
    release_at_depth(1.0);
    MotionSetpoint up;
    up.mode[Z] = EFFORT;
    up.effort[Z] = 20.0;
    up.surfacing = true;
    send(up);
    fly(0.5);
    ASSERT_NO_FATAL_FAILURE(crash());
    start_node();
    ASSERT_TRUE(until([this] { return armed; }));
    EXPECT_TRUE(still(3.0));
}

TEST_F(Pool, ARunThatEndedLongAgoIsNotTakenUp) {
    const std::map<std::string, double> soon{{"safety.resume_after_crash", 0.3}};
    stop_node();
    start_node(soon);
    release_at_depth(1.0);
    ASSERT_NO_FATAL_FAILURE(crash());
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    start_node(soon);
    EXPECT_TRUE(still(3.0));
    EXPECT_FALSE(armed);
}

TEST_F(Pool, LetsGoEvenWhileItsFrameIsBeingMoved) {
    release_at_depth(1.0);
    sensors.ekf = false;  // so that it takes a while
    ASSERT_TRUE(ask_for_pose_reset());
    ASSERT_TRUE(pushing());
    send(nothing());
    EXPECT_TRUE(still(0.2));
    sensors.ekf = true;
    fly(1.0);
    EXPECT_TRUE(still(2.0));
    EXPECT_TRUE(status.let_go);
}

TEST_F(Pool, GoesOnWithoutAnEkfThatConfirms) {
    start_ekf(false);
    release_at_depth(1.0);
    EXPECT_LT(distance({0.0, 0.0, -1.0, 0.0}), 0.05);
}
