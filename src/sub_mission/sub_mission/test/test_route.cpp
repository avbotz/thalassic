// The way around obstacles, over random courses. MissionTest's Moves go by it.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "sub_mission/route.hpp"

using namespace sub_mission;

namespace {

// How far the way from `a` to `b` passes from a point: by looking at 1000 places on it.
double clearance(const Point &point, const Point &a, const Point &b) {
    double nearest = distance(point, a);
    for (int i = 1; i <= 1000; ++i) {
        nearest = std::min(nearest, distance(point, {a.x + 0.001 * i * (b.x - a.x), a.y + 0.001 * i * (b.y - a.y)}));
    }
    return nearest;
}

std::vector<Obstacle> row(const double x, const double y, const double yaw) {
    std::vector<Obstacle> poles;
    for (const double left : {-1.5, 0.0, 1.5}) {
        poles.push_back({{x - left * std::sin(yaw), y + left * std::cos(yaw)}, 0.02, 0.72});
    }
    return poles;
}

}  // namespace

TEST(Route, KeepsClearOfEverythingOnAnyCourseAndIsNotLongForIt) {
    std::mt19937 random(1);
    std::uniform_real_distribution<double> anywhere(-1.0, 1.0);
    for (int run = 0; run < 200; ++run) {
        SCOPED_TRACE(run);
        std::vector<Obstacle> obstacles = row(0.0, 0.0, 0.3 * anywhere(random));
        const double yaw = anywhere(random);
        const Point slalom = {4.0 + anywhere(random), 3.0 * anywhere(random)};
        for (int i = 0; i < 3; ++i) {
            const auto poles = row(slalom.x + 2.0 * i * std::cos(yaw), slalom.y + 2.0 * i * std::sin(yaw), yaw);
            obstacles.insert(obstacles.end(), poles.begin(), poles.end());
        }
        const Point from = {5.0 + 8.0 * anywhere(random), 8.0 * anywhere(random)};
        const Point to = {5.0 + 8.0 * anywhere(random), 8.0 * anywhere(random)};
        const auto way = route(from, to, obstacles);
        ASSERT_FALSE(way.empty());
        EXPECT_EQ(distance(way.back(), to), 0.0);
        // Past four rows, half the width of each to the side is the most that there is to go around.
        EXPECT_LT(length(from, way), distance(from, to) + 6.0);
        const bool straight = std::ranges::all_of(
            obstacles, [&](const Obstacle &one) { return clearance(one.at, from, to) >= one.berth; });
        EXPECT_TRUE(!straight || way.size() == 1) << "nothing is in the way";
        Point at = from;
        double leeway = 0.1;  // of the first leg
        for (const Point &corner : way) {
            for (const auto &[pole, radius, berth] : obstacles) {
                // From closer than its berth it leads away.
                const double least = std::min({berth, distance(pole, at), distance(pole, corner)}) - leeway;
                ASSERT_GE(clearance(pole, at, corner), least - 1e-5);
            }
            at = corner;
            leeway = 0.0;
        }
    }
}

TEST(Route, IsKeptToByAVehicleALittleBesideIt) {
    const std::vector<Obstacle> poles = {{{3.0, 0.0}, 0.02, 0.8}, {{6.0, 1.7}, 0.02, 0.8}, {{6.0, -1.7}, 0.02, 0.8}};
    const Point to = {9.0, 0.0};
    const auto way = route({0.0, 0.1}, to, poles);
    ASSERT_GT(way.size(), 1u);
    // At each corner the next leg is open, wherever within 7 cm of the corner the vehicle is.
    for (std::size_t i = 0; i + 1 < way.size(); ++i) {
        for (double angle = 0.0; angle < 6.0; angle += 0.8) {
            const Point near = {way[i].x + 0.07 * std::cos(angle), way[i].y + 0.07 * std::sin(angle)};
            EXPECT_LT(distance(route(near, to, poles).front(), way[i + 1]), 0.01) << i << " " << angle;
        }
    }
}

TEST(Route, LeadsOnTopOfWhatItEndsOnAndOutOfNoRing) {
    const std::vector<Obstacle> table = {{{5.0, 0.0}, 0.7, 1.5}};
    EXPECT_EQ(route({0.0, 0.0}, {5.4, 0.2}, table).size(), 1u);
    EXPECT_EQ(route({4.98, 0.0}, {9.0, 0.0}, table).size(), 1u) << "nor is it in the way when it leaves again";
    EXPECT_GT(route({2.0, 0.0}, {9.0, 0.0}, table).size(), 1u);
    std::vector<Obstacle> ring;
    for (double angle = 0.0; angle < 6.2; angle += 0.5) {
        ring.push_back({{2.0 * std::cos(angle), 2.0 * std::sin(angle)}, 0.02, 0.7});
    }
    EXPECT_TRUE(route({0.0, 0.0}, {5.0, 0.0}, ring).empty());
}
