#include "actions.hpp"

#include "sub_mission/nodes/mission.hpp"

#include <functional>
#include <string>

namespace {

// Holds x, y, z and yaw where they come to rest, ending any velocity or spin left running.
class StopAction : public BT::SyncActionNode {
   public:
    StopAction(const std::string &name, const BT::NodeConfig &config, MissionNode &node)
        : BT::SyncActionNode(name, config), node_(node) {}

    static BT::PortsList providedPorts() { return {}; }

    BT::NodeStatus tick() override {
        node_.stop();
        return BT::NodeStatus::SUCCESS;
    }

   private:
    MissionNode &node_;
};

}  // namespace

void registerStopAction(BT::BehaviorTreeFactory &factory, MissionNode &node, rclcpp::Logger) {
    factory.registerNodeType<StopAction>("Stop", std::ref(node));
}
