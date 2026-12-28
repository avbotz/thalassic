#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "motion.hpp"

using namespace std::chrono_literals;

namespace sub_mission {

namespace {

constexpr double CORNER_RADIUS = 0.15;  // [m]
constexpr int MOST_CORNERS_LEFT_OUT = 3;

// For networks that find a crate once in 15 to 30 looks.
constexpr auto STAY = 6s;
constexpr auto STAY_LONGER = 3s;
constexpr unsigned MOST_REASONS = 5;
constexpr double STAYING_SPEED = 0.5;
constexpr double MOVED = 0.05;  // [m]

class Candidate {
   public:
    Candidate() = default;
    Candidate(std::string name, const Point& offset) : name_(std::move(name)), offset_(offset) {}

    std::optional<Point> place_to_stay(const Surroundings& surroundings, const double heading) {
        const Prop* found = name_.empty() ? nullptr : surroundings.prop(name_);
        if (found == nullptr) {
            return std::nullopt;
        }
        if (found->id != id_ || found->times_seen > sightings_) {
            id_ = found->id;
            sightings_ = found->times_seen;
            seen_again_ = MissionClock::now();
        }
        if (MissionClock::now() - seen_again_ > STAY + (std::min(sightings_, MOST_REASONS) - 1) * STAY_LONGER) {
            return std::nullopt;
        }
        const Pose at = origin(*found);
        const double c = std::cos(heading), s = std::sin(heading);
        return Point{at[X] - c * offset_.x + s * offset_.y, at[Y] - s * offset_.x - c * offset_.y};
    }

   private:
    std::string name_;
    Point offset_{};
    unsigned id_ = 0;
    unsigned sightings_ = 0;
    MissionClock::time_point seen_again_;
};

// Ends only by failing: a reactive parent stops it on a sighting.
class Spiral : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {
            BT::InputPort<double>("spacing", 0.25, "Meters between its turns"),
            BT::InputPort<double>("speed", 1.0, "Fraction of sub_control's speed limits"),
            BT::InputPort<std::string>("over", "",
                                       "What to stay over for a while once sub_vision has seen it: maybe_bin"),
            BT::InputPort<std::string>("tool", "", "Frame of the vehicle to bring there in place of base_link"),
            BT::InputPort<int>("timeout_msec", 45000, "FAILURE after this long"),
        };
    }

    BT::NodeStatus onStart() override {
        int timeout_msec = 0;
        std::string over, tool;
        if (!read("spacing", spacing_) || !read("speed", speed_) || !read("over", over) || !read("tool", tool) ||
            !read("timeout_msec", timeout_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        const tf2::Transform* mount = tool.empty() ? nullptr : mission_.tool(tool);
        if (!tool.empty() && mount == nullptr) {
            return BT::NodeStatus::FAILURE;
        }
        if (!(spacing_ > 0.0 && speed_ > 0.0 && speed_ <= 1.0)) {
            return refuse("spacing must be above 0 and speed in (0, 1]");
        }
        candidate_ = {over, mount != nullptr ? Point{mount->getOrigin().x(), mount->getOrigin().y()} : Point{}};
        staying_at_.reset();
        corner_ = {vehicle_.target(X), vehicle_.target(Y), 0.0, 0.0, 0.0, vehicle_.target(YAW)};
        side_ = 0;
        bumps_.clear();
        deadline_ = MissionClock::now() + std::chrono::milliseconds(timeout_msec);
        return go_to_next_corner();
    }

    BT::NodeStatus onRunning() override {
        if (const auto there = candidate_.place_to_stay(surroundings_, vehicle_.target(YAW))) {
            if (!staying_at_ || distance(*there, *staying_at_) > MOVED) {
                go_to(*there, STAYING_SPEED);
                staying_at_ = there;
            }
            return BT::NodeStatus::RUNNING;
        }
        if (std::exchange(staying_at_, std::nullopt)) {
            go_to({corner_[X], corner_[Y]}, speed_);
        }
        const auto progress = vehicle_.progress(id_, HORIZONTAL, CORNER_RADIUS);
        if (progress == Vehicle::Progress::REJECTED || progress == Vehicle::Progress::LOST ||
            MissionClock::now() >= deadline_) {
            return end();
        }
        if (progress == Vehicle::Progress::ARRIVED) {
            return go_to_next_corner();
        }
        if (progress == Vehicle::Progress::PENDING || !vehicle_.measures(HORIZONTAL)) {
            headway_.wait();
        } else {
            headway_.note(-vehicle_.distance(HORIZONTAL), PROGRESS);
        }
        if (headway_.is_stuck()) {
            RCLCPP_WARN(logger(), "%s: something is in the way.", name().c_str());
            bumps_.push_back(what_stopped(vehicle_, {corner_[X], corner_[Y]}));
            return go_to_next_corner();
        }
        return BT::NodeStatus::RUNNING;
    }

    void onHalted() override { vehicle_.hold(HORIZONTAL); }

   private:
    void go_to(const Point& to, const double speed) {
        id_ = vehicle_.move_to({to.x, to.y, UNSET, UNSET, UNSET, UNSET}, speed);
        headway_.restart();
    }

    // Forward, left, back, right, each length twice: 1, 1, 2, 2, 3, 3, ...
    void turn_corner() {
        const double length = spacing_ * (side_ / 2 + 1) * (side_ % 4 < 2 ? 1.0 : -1.0);
        const bool along = side_ % 2 == 0;
        corner_ = out_of(corner_, {along ? length : 0.0, along ? 0.0 : length, 0.0, 0.0, 0.0, 0.0});
        ++side_;
    }

    BT::NodeStatus go_to_next_corner() {
        std::vector<Obstacle> obstacles = surroundings_.obstacles(vehicle_.lowest_z(), NARROW, 0.0);
        for (const Point& bump : bumps_) {
            obstacles.push_back({bump, 0.0, NARROW});
        }
        const Point from = vehicle_.place();
        for (int left_out = 0; left_out <= MOST_CORNERS_LEFT_OUT; ++left_out) {
            turn_corner();
            const Point to = {corner_[X], corner_[Y]};
            const bool clear = std::ranges::all_of(obstacles, [&](const Obstacle& one) {
                return distance(one.at, to) > std::min(one.berth, distance(one.at, from));
            });
            if (clear && route(from, to, obstacles).size() == 1) {
                go_to(to, speed_);
                return BT::NodeStatus::RUNNING;
            }
        }
        return end();
    }

    BT::NodeStatus end() {
        vehicle_.hold(HORIZONTAL);
        return BT::NodeStatus::FAILURE;
    }

    double spacing_ = 0.0;  // [m]
    double speed_ = 1.0;
    Pose corner_{};
    int side_ = 0;
    std::uint64_t id_ = 0;
    std::vector<Point> bumps_;
    Headway headway_;
    MissionClock::time_point deadline_;
    Candidate candidate_;
    std::optional<Point> staying_at_;
};

}

void register_spiral(BT::BehaviorTreeFactory& factory, Mission& mission) {
    factory.registerNodeType<Spiral>("Spiral", std::ref(mission));
}

}
