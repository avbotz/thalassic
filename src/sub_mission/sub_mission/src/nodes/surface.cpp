#include <chrono>
#include <cmath>
#include <format>
#include <functional>
#include <optional>

#include "motion.hpp"

using namespace std::chrono_literals;

namespace sub_mission {

namespace {

// base_link floats at about -0.3: out of reach even with the depth's zero 0.4 m under water.
constexpr double ABOVE_WATER = 0.3;  // [m]
constexpr double ASCENT_SPEED = 0.6;
constexpr double RISE = 0.03;  // [m]
constexpr auto STOPPED_RISING = 2s;
constexpr double HULL_RADIUS = 0.69;  // [m]
constexpr double DRIFT = 0.3;         // [m]
constexpr Axes DEPTH = {false, false, true, false, false, false};

// The only way above the ceiling: a breach outside the octagon ends the run.
class Surface : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {
            BT::InputPort<bool>("anywhere", false, "Also outside the octagon, which ends the run"),
            BT::InputPort<int>("hold_msec", 5000, "Stay up this long"),
        };
    }

    BT::NodeStatus onStart() override {
        int hold_msec = 0;
        if (!read("anywhere", anywhere_) || !read("hold_msec", hold_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        if (!anywhere_ && from_middle() > inside()) {
            return refuse(std::format("not in the octagon, but {:.1f} m from its middle", from_middle()));
        }
        hold_ = std::chrono::milliseconds(hold_msec);
        up_since_.reset();
        rising_.restart(vehicle_.measured()[Z]);
        vehicle_.rise(ABOVE_WATER, ASCENT_SPEED);
        return BT::NodeStatus::RUNNING;
    }

    BT::NodeStatus onRunning() override {
        const auto now = MissionClock::now();
        const double z = vehicle_.measured()[Z];
        if (up_since_) {
            return now - *up_since_ >= hold_ ? BT::NodeStatus::SUCCESS : BT::NodeStatus::RUNNING;
        }
        if (!anywhere_ && from_middle() > inside() + DRIFT) {
            RCLCPP_ERROR(logger(), "%s: drifted out of the octagon, diving.", name().c_str());
            vehicle_.move_to({UNSET, UNSET, vehicle_.ceiling(), UNSET, UNSET, UNSET});
            return BT::NodeStatus::FAILURE;
        }
        rising_.note(z, RISE);
        // Where it stops rising is the surface, whatever the depth sensor says.
        if (z > vehicle_.ceiling() && rising_.idle() > STOPPED_RISING) {
            up_since_ = now;
            vehicle_.stay_up();
        } else if (rising_.is_stuck()) {
            RCLCPP_ERROR(logger(), "%s: held down at z = %.2f.", name().c_str(), z);
            vehicle_.hold(DEPTH);
            return BT::NodeStatus::FAILURE;
        }
        return BT::NodeStatus::RUNNING;
    }

    void onHalted() override { vehicle_.hold(DEPTH); }

   private:
    double inside() const { return mission_.measure("octagon_radius") - HULL_RADIUS; }

    double from_middle() const {
        const Prop* octagon = surroundings_.prop("octagon");
        if (octagon == nullptr) {
            return FAR;
        }
        const Pose at = into(origin(*octagon), vehicle_.measured());
        return std::hypot(at[X], at[Y]);
    }

    bool anywhere_ = false;
    MissionClock::duration hold_{};
    Headway rising_;
    std::optional<MissionClock::time_point> up_since_;
};

}

void register_surface(BT::BehaviorTreeFactory& factory, Mission& mission) {
    factory.registerNodeType<Surface>("Surface", std::ref(mission));
}

}
