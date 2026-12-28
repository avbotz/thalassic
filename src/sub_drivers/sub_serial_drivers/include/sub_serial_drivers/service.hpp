#pragma once

#include <functional>
#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>

namespace sub_serial_drivers {

using Answer = std::function<void(bool success, const std::string& message)>;

template <class Service>
std::shared_ptr<rclcpp::Service<Service>> serve(
    rclcpp::Node& node, const std::string& name,
    std::function<void(const typename Service::Request&, const Answer&)> handle) {
    return node.create_service<Service>(name, [handle](const std::shared_ptr<rclcpp::Service<Service>> service,
                                                       const std::shared_ptr<rmw_request_id_t> header,
                                                       const std::shared_ptr<typename Service::Request> request) {
        handle(*request, [service, header](bool success, const std::string& message) {
            typename Service::Response response;
            response.success = success;
            response.message = message;
            service->send_response(*header, response);
        });
    });
}

}
