// The rotations and the trajectories that everything in sub_control stands on, for any input.

#include "sub_control/trajectory.hpp"
#include "sub_control/utils.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <random>

using namespace sub_control;

using Eigen::AngleAxisd;
using Eigen::Vector3d;

TEST(Rotations, AreTheOnesThatEigenMakes) {
    std::mt19937 random(1);
    std::uniform_real_distribution<double> angle(-std::numbers::pi, std::numbers::pi);
    std::uniform_real_distribution<double> pitch(-1.4, 1.4);
    for (int k = 0; k < 500; ++k) {
        const Vector3d rpy{angle(random), pitch(random), angle(random)};
        const Eigen::Quaterniond q = quaternion_from_rpy(rpy);
        const Eigen::Quaterniond expected = AngleAxisd(rpy.z(), Vector3d::UnitZ()) *
                                            AngleAxisd(rpy.y(), Vector3d::UnitY()) *
                                            AngleAxisd(rpy.x(), Vector3d::UnitX());
        ASSERT_LT(q.angularDistance(expected), 1e-9);
        ASSERT_TRUE(rpy_from_quaternion(q).isApprox(rpy, 1e-6)) << rpy.transpose();

        // The error, turned about in the body, is what is missing, by the short way.
        const Vector3d other{angle(random), pitch(random), angle(random)};
        const Vector3d error = attitude_error(quaternion_from_rpy(other), q);
        ASSERT_LE(error.norm(), std::numbers::pi + 1e-9);
        ASSERT_LT((q * AngleAxisd(error.norm(), error.normalized())).angularDistance(quaternion_from_rpy(other)), 1e-6);

        // Body rates, by a small step of the angles
        const Vector3d rates{angle(random), angle(random), angle(random)};
        const Vector3d turned = attitude_error(quaternion_from_rpy(rpy + 1e-6 * rates), q) / 1e-6;
        ASSERT_LT((euler_rates_to_body(rpy, rates) - turned).norm(), 1e-3);
    }
}

// Whatever it was doing when the target changed.
TEST(Trajectories, ArriveStraightWithinTheLimitsAndDoNotOvershoot) {
    constexpr double DT = 0.02;
    std::mt19937 random(2);
    std::uniform_real_distribution<double> place(-6.0, 6.0);
    std::uniform_real_distribution<double> factor(0.5, 2.0);
    for (int k = 0; k < 40; ++k) {
        const ShaperLimits limits{0.5 * factor(random), 0.25 * factor(random), 0.5 * factor(random)};
        KinematicShaper<2> shaper;
        shaper.reset(Eigen::Vector2d(place(random), place(random)));
        Eigen::Vector2d start = shaper.position();
        for (int leg = 0; leg < 3; ++leg) {
            const Eigen::Vector2d target(place(random), place(random));
            const Eigen::Vector2d way = (target - start).normalized();
            const bool from_rest = leg != 1;
            const int cycles = leg == 0 ? 100 : 4000;  // the first is broken off
            Eigen::Vector2d last = shaper.acceleration();
            for (int c = 0; c < cycles; ++c) {
                shaper.update_position(target, limits, DT);
                ASSERT_LE(shaper.velocity().norm(), limits.max_velocity + 1e-6);
                ASSERT_LE(shaper.acceleration().norm(), limits.max_acceleration + 1e-6);
                ASSERT_LE((shaper.acceleration() - last).norm() / DT, limits.max_jerk + 1e-6);
                last = shaper.acceleration();
                if (from_rest) {
                    const Eigen::Vector2d gone = shaper.position() - start;
                    ASSERT_LT(std::fabs(gone.x() * way.y() - gone.y() * way.x()), 1e-3) << "beside the line";
                    ASSERT_LT((shaper.position() - target).dot(way), 0.01) << "past the target";
                }
            }
            if (leg > 0) {
                ASSERT_LT((shaper.position() - target).norm(), 1e-3);
                start = shaper.position();
            }
        }
    }
}
