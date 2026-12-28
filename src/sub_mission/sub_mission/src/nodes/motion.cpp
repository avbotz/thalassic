#include "motion.hpp"

#include <algorithm>
#include <cmath>

namespace sub_mission {

Point what_stopped(const Vehicle& vehicle, const Point& target) {
    constexpr double HULL_END = 0.46, HULL_SIDE = 0.35;  // [m]
    // m that the pole is beside the middle, if it has turned the vehicle by TURNED [rad] or more.
    constexpr double BESIDE = 0.25, TURNED = 0.3;
    const auto [x, y] = vehicle.place();
    const double heading = vehicle.measured()[YAW], sent = vehicle.target(YAW);
    const double way = std::round(normalize_angle(std::atan2(target.y - y, target.x - x) - sent) / M_PI_2) * M_PI_2;
    const double along = std::fabs(std::cos(way)) > 0.5 ? HULL_END : HULL_SIDE;
    const double beside = BESIDE * std::clamp(normalize_angle(heading - sent) / TURNED, -1.0, 1.0);
    const double c = std::cos(heading + way), s = std::sin(heading + way);
    return {x + c * along - s * beside, y + s * along + c * beside};
}

namespace {

class SavePose : public MissionAction<BT::SyncActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {BT::OutputPort<double>("x", "In the run's frame, m"),
                BT::OutputPort<double>("y", "In the run's frame, m"),
                BT::OutputPort<double>("yaw", "In the run's frame, rad")};
    }

    BT::NodeStatus tick() override {
        setOutput("x", vehicle_.target(X));
        setOutput("y", vehicle_.target(Y));
        setOutput("yaw", vehicle_.target(YAW));
        return BT::NodeStatus::SUCCESS;
    }
};

}

void register_motion_nodes(BT::BehaviorTreeFactory& factory, Mission& mission) {
    register_move(factory, mission);
    register_spin(factory, mission);
    register_spiral(factory, mission);
    register_surface(factory, mission);
    factory.registerNodeType<SavePose>("SavePose", std::ref(mission));
}

}
