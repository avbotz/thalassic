// Reruns `mission` from the top after each kill and release, so a diver can restart a botched run.

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "ament_index_cpp/get_package_prefix.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "sub_mission/resources.hpp"

namespace {

using namespace std::chrono_literals;

// Watches the kill switch and passes the mission parameters to the `mission` child, whose node shares the namespace.
class RestartNode : public rclcpp::Node {
   public:
    RestartNode() : rclcpp::Node("mission_restart") {
        mission = this->declare_parameter<std::string>("mission", "");
        role = this->declare_parameter<std::string>("role", "SURVEY");
        groot_port = this->declare_parameter<std::int64_t>("groot_port", 5555);
        // `mission` checks these too, but only once the kill switch is released, in the water.
        if (mission.empty()) {
            throw std::invalid_argument("sub_mission restart needs a mission: -p mission:=<name or path>");
        }
        if (role != "SURVEY" && role != "SEARCH") {
            throw std::invalid_argument("sub_mission role must be SURVEY or SEARCH");
        }
        if (groot_port < 0 || groot_port > 65534) {
            throw std::invalid_argument("sub_mission groot_port must be 0 (off) or a port up to 65534");
        }
        // Deeper than the one latched state, so a kill and its release both arrive between two polls.
        kill_sub_ = this->create_subscription<std_msgs::msg::Bool>(
            "kill_switch", rclcpp::QoS(10).transient_local(),
            [this](const std_msgs::msg::Bool &msg) { kill_callback(msg); });
    }

    bool subAlive() const { return !killed_; }
    // Times the kill switch has gone from released to killed.
    std::uint64_t kills() const { return kills_; }

    std::string mission;
    std::string role;
    std::int64_t groot_port;

   private:
    void kill_callback(const std_msgs::msg::Bool &msg) {
        if (msg.data && !killed_) {
            ++kills_;
        }
        killed_ = msg.data;
    }

    bool killed_ = true;
    std::uint64_t kills_ = 0;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr kill_sub_;
};

volatile std::sig_atomic_t shutdown_requested = 0;
pid_t active_child = -1;

void handle_signal(int) { shutdown_requested = 1; }

// Whether the child exited (and was reaped) within `timeout`.
bool wait_for_exit(const pid_t pid, const std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (waitpid(pid, nullptr, WNOHANG) == 0) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(100ms);
    }
    return true;
}

void terminate_child(const rclcpp::Logger &logger) {
    const pid_t pid = active_child;
    if (pid <= 0) {
        return;
    }
    RCLCPP_INFO(logger, "Stopping mission process %d.", pid);
    for (const auto &[signal, timeout] : {std::pair{SIGINT, 3s}, {SIGTERM, 2s}, {SIGKILL, 1s}}) {
        kill(pid, signal);
        if (wait_for_exit(pid, timeout)) {
            break;
        }
        RCLCPP_WARN(logger, "Mission process %d did not exit after %s.", pid, strsignal(signal));
    }
    active_child = -1;
}

void log_exit(const rclcpp::Logger &logger, const pid_t pid, const int status) {
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        RCLCPP_INFO(logger, "Mission process %d exited.", pid);
    } else if (WIFEXITED(status)) {
        RCLCPP_ERROR(logger, "Mission process %d exited with status %d.", pid, WEXITSTATUS(status));
    } else if (WIFSIGNALED(status)) {
        RCLCPP_ERROR(logger, "Mission process %d was killed by signal %d (%s).", pid, WTERMSIG(status),
                     strsignal(WTERMSIG(status)));
    }
}

bool sub_alive(const std::shared_ptr<RestartNode> &node) {
    rclcpp::spin_some(node);
    return node->subAlive();
}

// Whether the kill switch has been engaged, however briefly, since `kills`.
bool killed_since(const std::shared_ptr<RestartNode> &node, const std::uint64_t kills) {
    rclcpp::spin_some(node);
    return node->kills() != kills;
}

}  // namespace

int main(int argc, char **argv) {
    // SIGINT/SIGTERM handled here, not by rclcpp, so the mission process is stopped before this one exits.
    RCLCPP_INFO(rclcpp::get_logger("restart"), "Init node");
    rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    const rclcpp::Logger logger = rclcpp::get_logger("restart");
    std::shared_ptr<RestartNode> node;
    try {
        node = std::make_shared<RestartNode>();
    } catch (const std::exception &error) {
        RCLCPP_FATAL(logger, "%s", error.what());
        rclcpp::shutdown();
        return EXIT_FAILURE;
    }
    const std::string mission_path = resolveMissionPath(node->mission);
    std::error_code error;
    if (!std::filesystem::exists(mission_path, error)) {
        RCLCPP_FATAL(logger, "Mission file '%s' does not exist.", mission_path.c_str());
        rclcpp::shutdown();
        return EXIT_FAILURE;
    }

    // Built before fork(): between fork() and exec the child may only make async-signal-safe calls.
    const std::string executable = ament_index_cpp::get_package_prefix("sub_mission") + "/lib/sub_mission/mission";
    if (access(executable.c_str(), X_OK) != 0) {
        RCLCPP_FATAL(logger, "No mission executable at '%s'.", executable.c_str());
        rclcpp::shutdown();
        return EXIT_FAILURE;
    }
    std::vector<std::string> arguments = {executable, "--ros-args"};
    // Named as common_launch.py names `mission` when it runs it directly.
    arguments.insert(arguments.end(), {"-r", "__node:=sub_mission"});
    const std::string node_namespace = node->get_namespace();
    if (!node_namespace.empty() && node_namespace != "/") {
        arguments.insert(arguments.end(), {"-r", "__ns:=" + node_namespace});
    }
    const bool sim_time = node->get_parameter("use_sim_time").as_bool();
    arguments.insert(arguments.end(), {"-p", "mission:=" + node->mission, "-p", "role:=" + node->role, "-p",
                                       "groot_port:=" + std::to_string(node->groot_port), "-p",
                                       std::string("use_sim_time:=") + (sim_time ? "true" : "false")});
    std::vector<char *> child_argv;
    for (std::string &argument : arguments) {
        child_argv.push_back(argument.data());
    }
    child_argv.push_back(nullptr);

    while (rclcpp::ok() && !shutdown_requested) {
        if (!sub_alive(node)) {
            RCLCPP_INFO(logger, "Sub is killed, waiting...");
        }
        while (rclcpp::ok() && !shutdown_requested && !sub_alive(node)) {
            std::this_thread::sleep_for(0.5s);
        }
        if (!rclcpp::ok() || shutdown_requested) {
            break;
        }
        // Any kill from here on ends this run, however short: sub_control re-zeroes the pose at every release.
        const std::uint64_t kills = node->kills();

        RCLCPP_INFO(logger, "Sub is alive. Activate mission.");

        const pid_t pid = fork();
        if (pid < 0) {
            RCLCPP_ERROR(logger, "Failed to fork mission process: %s", std::strerror(errno));
            std::this_thread::sleep_for(1s);
            continue;
        }

        if (pid == 0) {
            // Own session, so a Ctrl-C meant for this process doesn't reach it: terminate_child() stops it.
            setsid();
            execv(child_argv[0], child_argv.data());
            // _exit, not exit: atexit handlers and DDS state are the parent's.
            _exit(127);
        }

        active_child = pid;
        while (rclcpp::ok() && !shutdown_requested) {
            int status = 0;
            if (waitpid(pid, &status, WNOHANG) == pid) {
                log_exit(logger, pid, status);
                active_child = -1;
                break;
            }

            if (killed_since(node, kills)) {
                RCLCPP_INFO(logger, "Sub was killed. Deactivate mission.");
                terminate_child(logger);
                break;
            }

            std::this_thread::sleep_for(0.5s);
        }

        if (active_child > 0) {
            terminate_child(logger);
        }

        // Run again only after a kill and release, however the mission ended.
        while (rclcpp::ok() && !shutdown_requested && !killed_since(node, kills)) {
            std::this_thread::sleep_for(0.5s);
        }
    }

    terminate_child(logger);
    rclcpp::shutdown();
    return 0;
}
