// Reruns `mission` from the top at each new run, so a diver can restart a botched one.

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <thread>

#include "ament_index_cpp/get_package_prefix.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sub_mission/supervisor.hpp"

namespace {

using namespace std::chrono_literals;

volatile std::sig_atomic_t shutdown_requested = 0;

void handle_signal(int) { shutdown_requested = 1; }

}  // namespace

int main(int argc, char **argv) {
    // SIGINT/SIGTERM handled here, not by rclcpp, so the mission process is stopped before this one exits.
    RCLCPP_INFO(rclcpp::get_logger("restart"), "Init node");
    rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::shared_ptr<Supervisor> supervisor;
    try {
        // Not XDG_RUNTIME_DIR: that goes with the login session, which ends when the tether is pulled.
        supervisor = std::make_shared<Supervisor>(
            ament_index_cpp::get_package_prefix("sub_mission") + "/lib/sub_mission/mission",
            std::filesystem::temp_directory_path());
    } catch (const std::exception &error) {
        RCLCPP_FATAL(rclcpp::get_logger("restart"), "%s", error.what());
        rclcpp::shutdown();
        return EXIT_FAILURE;
    }

    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(supervisor);
    while (rclcpp::ok() && !shutdown_requested) {
        executor.spin_some();
        supervisor->step();
        std::this_thread::sleep_for(50ms);
    }

    supervisor->stop();
    supervisor->forget();
    rclcpp::shutdown();
    return EXIT_SUCCESS;
}
