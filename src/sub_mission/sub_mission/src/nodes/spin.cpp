#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>

#include "motion.hpp"

namespace sub_mission {

namespace {

constexpr Axes YAW_ONLY = {false, false, false, false, false, true};
// So that the streamed velocity never runs out.
constexpr auto RESEND = std::chrono::milliseconds(static_cast<int>(Vehicle::STREAM_TIMEOUT * 250));
// The final heading is commanded as late as sub_control can brake: it turns at full rate.
constexpr double HANDOFF = 0.2;         // [rad]
constexpr double MAX_HANDOFF = M_PI_2;  // [rad]
constexpr double BRAKING = 0.8;         // [rad/s^2], a little under sub_control's

// Whole turns undo the turns so far: the gyro's scale error adds up, to 10 degrees in a run.
class Spin : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;

    static BT::PortsList providedPorts() {
        return {
            BT::InputPort<double>(
                "yaw", 2.0 * M_PI,
                "Radians to turn; positive turns left. Whole turns go whichever way undoes earlier ones"),
            BT::InputPort<double>("rate", 0.5, "rad/s"),
        };
    }

    BT::NodeStatus onStart() override {
        if (!read("yaw", turn_) || !read("rate", rate_)) {
            return BT::NodeStatus::FAILURE;
        }
        if (!std::isfinite(turn_) || !std::isfinite(rate_) || rate_ == 0.0) {
            return refuse("needs a finite yaw and a finite, non-zero rate");
        }
        if (std::fabs(turn_) <= ANGLE_TOLERANCE) {
            return BT::NodeStatus::SUCCESS;
        }
        rate_ = std::fabs(rate_);
        if (is_whole() && vehicle_.turned() * direction() > M_PI_4) {
            turn_ = -turn_;
        }
        final_yaw_ = vehicle_.target(YAW) + turn_;
        last_yaw_ = vehicle_.measured()[YAW];
        turned_ = 0.0;
        stage_ = Stage::TURNING;
        headway_.restart(0.0);
        const auto now = MissionClock::now();
        resend_ = now;
        deadline_ = now + move_timeout(0.0, 0.0, turn_);
        RCLCPP_INFO(logger(), "%s: %.2f rad at %.2f rad/s", name().c_str(), turn_, rate_);
        return onRunning();
    }

    BT::NodeStatus onRunning() override {
        measure();
        const double handoff = std::min(HANDOFF + rate_ * rate_ / (2.0 * BRAKING), MAX_HANDOFF);
        if (stage_ == Stage::TURNING && turned_ >= std::fabs(turn_) - handoff) {
            stage_ = Stage::SETTLING;
            id_ = vehicle_.move_to({UNSET, UNSET, UNSET, UNSET, UNSET, final_yaw_});
        }
        if (stage_ == Stage::SETTLING) {
            const auto progress = vehicle_.progress(id_, YAW_ONLY);
            if (progress == Vehicle::Progress::ARRIVED) {
                return BT::NodeStatus::SUCCESS;
            }
            if (progress == Vehicle::Progress::REJECTED || progress == Vehicle::Progress::LOST) {
                return fail("lost the final heading (sub_control's log says why)");
            }
        } else if (MissionClock::now() >= resend_) {
            vehicle_.turn(direction() * rate_);
            resend_ = MissionClock::now() + RESEND;
        }
        if (headway_.is_stuck()) {
            return fail("stuck");
        }
        return MissionClock::now() < deadline_ ? BT::NodeStatus::RUNNING : fail("timed out");
    }

    void onHalted() override { vehicle_.hold(YAW_ONLY); }

   private:
    enum class Stage { TURNING, SETTLING };

    double direction() const { return std::copysign(1.0, turn_); }

    bool is_whole() const {
        const double whole = 2.0 * M_PI * std::round(turn_ / (2.0 * M_PI));
        return whole != 0.0 && std::fabs(turn_ - whole) < 0.001 * std::fabs(whole);
    }

    void measure() {
        const double yaw = vehicle_.measured()[YAW];
        turned_ += direction() * normalize_angle(yaw - last_yaw_);
        last_yaw_ = yaw;
        const double least = std::max(ANGLE_PROGRESS, rate_ * std::chrono::duration<double>(STUCK_AFTER).count() / 4.0);
        headway_.note(turned_, stage_ == Stage::SETTLING ? ANGLE_PROGRESS : least);
    }

    BT::NodeStatus fail(const char* why) {
        RCLCPP_WARN(logger(), "%s: %s after %.2f of %.2f rad.", name().c_str(), why, turned_, std::fabs(turn_));
        vehicle_.hold(YAW_ONLY);
        return BT::NodeStatus::FAILURE;
    }

    double turn_ = 0.0;  // [rad]
    double rate_ = 0.0;  // [rad/s]
    double final_yaw_ = 0.0;
    double last_yaw_ = 0.0;
    double turned_ = 0.0;  // [rad]
    Stage stage_ = Stage::TURNING;
    std::uint64_t id_ = 0;
    Headway headway_;
    MissionClock::time_point deadline_;
    MissionClock::time_point resend_;
};

}

void register_spin(BT::BehaviorTreeFactory& factory, Mission& mission) {
    factory.registerNodeType<Spin>("Spin", std::ref(mission));
}

}
