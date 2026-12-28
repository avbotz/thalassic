#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <string>

#include "nodes.hpp"
#include "sub_mission/mission_clock.hpp"

using namespace std::chrono_literals;

namespace sub_mission {

namespace {

constexpr auto SERVICE_WAIT = 2s;
constexpr auto ANSWER_WAIT = 3s;

template <class Service>
class ServoAction : public MissionAction<BT::StatefulActionNode> {
   public:
    using MissionAction::MissionAction;
    using Request = typename Service::Request;
    using Client = typename rclcpp::Client<Service>::SharedPtr;
    using Answer = typename rclcpp::Client<Service>::SharedFuture;

    BT::NodeStatus onStart() override {
        request_ = std::make_shared<Request>();
        stage_ = Stage::LOOKING_FOR_THE_DRIVER;
        since_ = MissionClock::now();
        const BT::NodeStatus prepared = prepare(*request_);
        return prepared == BT::NodeStatus::RUNNING ? onRunning() : prepared;
    }

    BT::NodeStatus onRunning() override {
        const auto now = MissionClock::now();
        if (stage_ == Stage::LOOKING_FOR_THE_DRIVER) {
            if (!client()->service_is_ready()) {
                return now - since_ < SERVICE_WAIT ? BT::NodeStatus::RUNNING
                                                   : refuse(std::string("no ") + client()->get_service_name());
            }
            answer_ = client()->async_send_request(request_).future.share();
            on_asked(answer_);
            stage_ = Stage::ASKED;
            since_ = now;
        }
        if (answer_.wait_for(0s) != std::future_status::ready) {
            return now - since_ < ANSWER_WAIT ? BT::NodeStatus::RUNNING
                                              : refuse(std::string(client()->get_service_name()) + " does not answer");
        }
        const auto response = answer_.get();
        if (!response->success) {
            return refuse(response->message);
        }
        RCLCPP_INFO(logger(), "%s: %s", name().c_str(), response->message.c_str());
        on_done();
        return BT::NodeStatus::SUCCESS;
    }

    void onHalted() override {}

   protected:
    virtual const Client& client() const = 0;
    virtual BT::NodeStatus prepare(Request& request) = 0;
    // The driver may act from now on, whatever becomes of this node.
    virtual void on_asked(const Answer&) {}
    virtual void on_done() {}

   private:
    enum class Stage { LOOKING_FOR_THE_DRIVER, ASKED };

    std::shared_ptr<Request> request_;
    Answer answer_;
    Stage stage_ = Stage::LOOKING_FOR_THE_DRIVER;
    MissionClock::time_point since_;
};

// Once in a run: met again, it succeeds at once.
template <class Service>
class LetGo : public ServoAction<Service> {
   public:
    using ServoAction<Service>::ServoAction;
    using typename ServoAction<Service>::Request;
    using typename ServoAction<Service>::Answer;

    static BT::PortsList providedPorts() {
        return {BT::InputPort<int>(
            "id", "0 or 1, and 0 first, as one servo opens both tubes; {@torpedo} and {@marker} are the next")};
    }

   protected:
    virtual std::string kind() const = 0;
    virtual void fill(Request& request, int which, bool open) const = 0;

    BT::NodeStatus prepare(Request& request) override {
        if (!this->read("id", id_)) {
            return BT::NodeStatus::FAILURE;
        }
        if (id_ != 0 && id_ != 1) {
            return this->refuse("there is no " + item());
        }
        if (this->mission_.payload.is_spent(item())) {
            RCLCPP_WARN(this->logger(), "%s: %s is already gone.", this->name().c_str(), item().c_str());
            return BT::NodeStatus::SUCCESS;
        }
        fill(request, id_, true);
        return BT::NodeStatus::RUNNING;
    }

    void on_asked(const Answer& answer) override {
        this->mission_.payload.expect(item(), [answer]() -> std::optional<bool> {
            const bool answered = answer.wait_for(0s) == std::future_status::ready;
            return answered ? std::optional(answer.get()->success) : std::nullopt;
        });
    }

    void on_done() override {
        this->mission_.collect_answers();
        auto close = std::make_shared<Request>();
        fill(*close, id_, false);
        this->client()->async_send_request(close);
    }

   private:
    std::string item() const { return kind() + "_" + std::to_string(id_); }

    int id_ = 0;
};

class FireTorpedo : public LetGo<Mission::LaunchTorpedo> {
   public:
    using LetGo::LetGo;

   protected:
    const Client& client() const override { return mission_.launch_torpedo; }
    std::string kind() const override { return "torpedo"; }
    void fill(Request& request, const int which, const bool open) const override {
        request.torpedo_id = static_cast<std::uint8_t>(which);
        request.open = open;
    }
};

class DropMarker : public LetGo<Mission::SetDropper> {
   public:
    using LetGo::LetGo;

   protected:
    const Client& client() const override { return mission_.set_dropper; }
    std::string kind() const override { return "marker"; }
    void fill(Request& request, const int which, const bool open) const override {
        request.dropper_id = static_cast<std::uint8_t>(which);
        request.open = open;
    }
};

class Grabber : public ServoAction<Mission::SetGrabber> {
   public:
    using ServoAction::ServoAction;

    static BT::PortsList providedPorts() { return {BT::InputPort<bool>("closed", "true grabs, false lets go")}; }

   protected:
    const Client& client() const override { return mission_.set_grabber; }
    BT::NodeStatus prepare(Request& request) override {
        bool closed = false;
        if (!read("closed", closed)) {
            return BT::NodeStatus::FAILURE;
        }
        request.open = !closed;
        return BT::NodeStatus::RUNNING;
    }
};

}

void register_actuator_nodes(BT::BehaviorTreeFactory& factory, Mission& mission) {
    factory.registerNodeType<FireTorpedo>("FireTorpedo", std::ref(mission));
    factory.registerNodeType<DropMarker>("DropMarker", std::ref(mission));
    factory.registerNodeType<Grabber>("Grabber", std::ref(mission));
}

}
