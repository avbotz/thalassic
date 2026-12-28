#include <chrono>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <memory>

#include "rclcpp/rclcpp.hpp"
#include "sub_mission/mission_node.hpp"
#include "sub_mission/watchdog.hpp"

using namespace std::chrono_literals;

namespace {

volatile std::sig_atomic_t stop_requested = 0;

}

int main(int argc, char** argv) {
    // Not rclcpp's handlers: the vehicle has to be stopped before the context shuts down.
    rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
    for (const int signal : {SIGINT, SIGTERM}) {
        std::signal(signal, [](int) { stop_requested = 1; });
    }

    std::shared_ptr<sub_mission::MissionNode> node;
    try {
        node = std::make_shared<sub_mission::MissionNode>();
    } catch (const std::exception& error) {
        RCLCPP_FATAL(rclcpp::get_logger("sub_mission"), "%s", error.what());
        rclcpp::shutdown();
        return EXIT_FAILURE;
    }
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    sub_mission::Watchdog watchdog(10s);
    while (!stop_requested) {
        watchdog.feed();
        executor.spin_once(50ms);
    }
    node->shut_down();
    rclcpp::shutdown();
    return EXIT_SUCCESS;
}
