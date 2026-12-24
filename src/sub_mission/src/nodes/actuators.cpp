#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include "nodes.hpp"
#include "sub_mission/mission_clock.hpp"

using namespace std::chrono_literals;

namespace {

BT::PortsList::value_type dwellPort() {
    return BT::InputPort<int>("dwell_msec", 0, "Keep still this much longer than the servo takes");
}

// Asks a driver to move a servo, without ever waiting inside a tick. SUCCESS once the driver has said yes, which it
// does when the servo has had its time and let go of what it held, and dwell_msec has passed.
template <class Service>
class ServoAction : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;
    using Request = typename Service::Request;
    using Client = typename rclcpp::Client<Service>::SharedPtr;
    using Answer = typename rclcpp::Client<Service>::SharedFuture;

    BT::NodeStatus onStart() override {
        int dwell_msec = 0;
        if (!read("dwell_msec", dwell_msec)) {
            return BT::NodeStatus::FAILURE;
        }
        dwell = std::chrono::milliseconds(dwell_msec);
        request = std::make_shared<Request>();
        phase = Phase::FINDING;
        since = MissionClock::now();
        const BT::NodeStatus prepared = prepare(*request);
        return prepared == BT::NodeStatus::RUNNING ? onRunning() : prepared;
    }

    BT::NodeStatus onRunning() override {
        const auto now = MissionClock::now();
        if (phase == Phase::FINDING) {
            if (!client()->service_is_ready()) {
                return now - since < SERVICE_WAIT ? BT::NodeStatus::RUNNING
                                                  : refuse(std::string("no ") + client()->get_service_name());
            }
            answer = client()->async_send_request(request).future.share();
            asked(answer);
            phase = Phase::ASKED;
            since = now;
        }
        if (phase == Phase::ASKED) {
            if (answer.wait_for(0s) != std::future_status::ready) {
                return now - since < ANSWER_WAIT
                           ? BT::NodeStatus::RUNNING
                           : refuse(std::string(client()->get_service_name()) + " does not answer");
            }
            const auto response = answer.get();
            if (!response->success) {
                return refuse(response->message);
            }
            RCLCPP_INFO(logger(), "%s: %s", name().c_str(), response->message.c_str());
            mission.collect();
            phase = Phase::DWELLING;
            since = now;
        }
        if (now - since < dwell) {
            return BT::NodeStatus::RUNNING;
        }
        release();
        return BT::NodeStatus::SUCCESS;
    }

    void onHalted() override {}

   protected:
    virtual const Client &client() const = 0;
    // Fills the request from the ports. RUNNING goes ahead with it, anything else is the node's result.
    virtual BT::NodeStatus prepare(Request &request) = 0;
    // The request is out, and the driver may act on it whatever becomes of this node.
    virtual void asked(const Answer &) {}
    // The dwell is over.
    virtual void release() {}

   private:
    static constexpr auto SERVICE_WAIT = 2s;
    static constexpr auto ANSWER_WAIT = 3s;

    enum class Phase { FINDING, ASKED, DWELLING };

    std::shared_ptr<Request> request;
    Answer answer;
    Phase phase = Phase::FINDING;
    MissionClock::time_point since;
    MissionClock::duration dwell{};
};

// Lets one torpedo or marker go, once in a run: a tree that comes back to it after that carries on at once.
template <class Service>
class LetGo : public ServoAction<Service> {
   public:
    using ServoAction<Service>::ServoAction;
    using typename ServoAction<Service>::Request;
    using typename ServoAction<Service>::Answer;

    static BT::PortsList providedPorts() {
        return {BT::InputPort<int>("id", "0 or 1, and 0 first; {@torpedo} and {@marker} are the next"), dwellPort()};
    }

   protected:
    virtual std::string payload(int which) const = 0;
    virtual void fill(Request &request, int which, bool open) const = 0;

    BT::NodeStatus prepare(Request &request) override {
        if (!this->read("id", id)) {
            return BT::NodeStatus::FAILURE;
        }
        if (id != 0 && id != 1) {
            return this->refuse("there is no " + payload(id));
        }
        if (this->mission.progress.spent.contains(payload(id))) {
            RCLCPP_WARN(this->logger(), "%s: %s is already gone.", this->name().c_str(), payload(id).c_str());
            return BT::NodeStatus::SUCCESS;
        }
        fill(request, id, true);
        return BT::NodeStatus::RUNNING;
    }

    void asked(const Answer &answer) override { expect(id, answer); }

    void expect(const int which, const Answer &answer) {
        this->mission.expect(payload(which), [answer]() -> std::optional<bool> {
            return answer.wait_for(0s) == std::future_status::ready ? std::optional(answer.get()->success)
                                                                    : std::nullopt;
        });
    }

    // Back to shut, whatever the driver says to it.
    void release() override {
        auto close = std::make_shared<Request>();
        fill(*close, id, false);
        this->client()->async_send_request(close);
    }

    int id = 0;
};

class FireTorpedo : public LetGo<MissionNode::LaunchTorpedo> {
   public:
    using LetGo::LetGo;

   protected:
    const Client &client() const override { return mission.launch_torpedo; }
    std::string payload(const int which) const override { return "torpedo_" + std::to_string(which); }
    void fill(Request &request, const int which, const bool open) const override {
        request.torpedo_id = static_cast<std::uint8_t>(which);
        request.open = open;
    }
    void asked(const Answer &answer) override {
        // One servo opens both tubes, the first on the way to the second.
        if (id == 1 && !mission.progress.spent.contains(payload(0))) {
            RCLCPP_WARN(logger(), "%s: torpedo_1 before torpedo_0, which the servo lets go too.", name().c_str());
            expect(0, answer);
        }
        expect(id, answer);
    }
};

class DropMarker : public LetGo<MissionNode::SetDropper> {
   public:
    using LetGo::LetGo;

   protected:
    const Client &client() const override { return mission.set_dropper; }
    std::string payload(const int which) const override { return "marker_" + std::to_string(which); }
    void fill(Request &request, const int which, const bool open) const override {
        request.dropper_id = static_cast<std::uint8_t>(which);
        request.open = open;
    }
};

class Grabber : public ServoAction<MissionNode::SetGrabber> {
   public:
    using ServoAction::ServoAction;

    static BT::PortsList providedPorts() {
        return {BT::InputPort<bool>("closed", "true grabs, false lets go"), dwellPort()};
    }

   protected:
    const Client &client() const override { return mission.set_grabber; }
    BT::NodeStatus prepare(Request &request) override {
        bool closed = false;
        if (!read("closed", closed)) {
            return BT::NodeStatus::FAILURE;
        }
        request.open = !closed;
        return BT::NodeStatus::RUNNING;
    }
};

}  // namespace

void registerActuatorNodes(BT::BehaviorTreeFactory &factory, MissionNode &mission) {
    factory.registerNodeType<FireTorpedo>("FireTorpedo", std::ref(mission));
    factory.registerNodeType<DropMarker>("DropMarker", std::ref(mission));
    factory.registerNodeType<Grabber>("Grabber", std::ref(mission));
}
