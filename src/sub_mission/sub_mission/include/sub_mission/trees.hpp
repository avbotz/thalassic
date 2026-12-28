#pragma once

#include <memory>
#include <string>

#include "behaviortree_cpp/bt_factory.h"
#include "behaviortree_cpp/loggers/abstract_logger.h"
#include "behaviortree_cpp/loggers/groot2_publisher.h"
#include "sub_mission/mission.hpp"
#include "sub_mission/parameters.hpp"

namespace sub_mission {

void register_nodes(BT::BehaviorTreeFactory& factory, Mission& mission);

// The blackboard for every tree to read, besides the `sizes` by name (@gate_lane, m):
//   @role               SURVEY or SEARCH: the parameter's, then that of the lane taken
//   @left_role          whose pictures hang on the gate's left
//   @panel_read         1 if that was read off it
//   @side               +1 after the gate's left lane, -1 after its right
//   @passed_unseen      1 until it is seen whether that was through the gate; 2: most likely, by an unknown lane
//   @rows               of the slalom passed
//   @objects            in baskets
//   @shut               1 while the gripper's jaws may be shut
//   @surfaced           1 once it was up in the octagon
//   @start_heading      rad, nan if unknown
//   @home_x _y _yaw     the start, then just past the gate, facing down the course
//   @torpedo @marker    the next one to let go, 2 when none is left
//   @grabber            1 if there is one
//   @filled             the crate with a marker in it
//   @time_left          of the run, s
class MissionTree {
   public:
    MissionTree(const MissionParameters& parameters, Mission& mission);

    void publish_to_groot(unsigned port);
    BT::NodeStatus tick();
    void halt() { tree_.haltTree(); }

    std::string role() { return tree_.rootBlackboard()->get<std::string>("role"); }
    void refresh_blackboard();
    BlackboardEntries blackboard();
    void restore_blackboard(const BlackboardEntries& entries);

   private:
    Mission& mission_;
    std::unique_ptr<BT::StatusChangeLogger> log_;
    std::unique_ptr<BT::Groot2Publisher> groot_;
    BT::Tree tree_;  // last, so that the others still see its end
};

}
