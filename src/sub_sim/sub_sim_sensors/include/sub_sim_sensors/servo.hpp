#ifndef SUB_SIM_SENSORS_SERVO_HPP_
#define SUB_SIM_SENSORS_SERVO_HPP_

#include <rmw/types.h>
#include <chrono>
#include <functional>
#include <list>
#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>

namespace sub_sim_sensors {

// What the services of the simulated actuators share with sub_low's: the servo takes a moment, and the answer comes
// once it has had time to move, SERVO_TIME after the request. On the node's clock, without holding up its executor.
class Servo {
   public:
    static constexpr std::chrono::milliseconds SERVO_TIME{1000};

    explicit Servo(rclcpp::Node& node) : node_(node) {}

    // Runs `action` once, `delay` from now.
    void after(std::chrono::milliseconds delay, std::function<void()> action) {
        timers_.remove_if([](const rclcpp::TimerBase::SharedPtr& timer) { return timer->is_canceled(); });
        timers_.push_back(node_.create_timer(delay, [action = std::move(action)](rclcpp::TimerBase& timer) {
            timer.cancel();
            action();
        }));
    }

    template <class Service>
    static void respond(const std::shared_ptr<rclcpp::Service<Service>>& service, const rmw_request_id_t& header,
                        bool success, const std::string& message) {
        typename Service::Response response;
        response.success = success;
        response.message = message;
        rmw_request_id_t id = header;
        service->send_response(id, response);
    }

   private:
    rclcpp::Node& node_;
    std::list<rclcpp::TimerBase::SharedPtr> timers_;
};

}  // namespace sub_sim_sensors

#endif  // SUB_SIM_SENSORS_SERVO_HPP_
