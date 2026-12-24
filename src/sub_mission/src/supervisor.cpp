#include "sub_mission/supervisor.hpp"

#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

#include "sub_mission/resources.hpp"

using namespace std::chrono_literals;

namespace {

constexpr auto LOOK_EVERY = 2s;
// A step comes every 50 ms. What it is late by is not counted as the mission's silence: this process stood still then,
// as it does while it checks a mission, and as the whole computer may.
constexpr std::chrono::nanoseconds LONGEST_STEP = 100ms;

// -1, with errno set, if there can be no new process.
pid_t spawn(std::vector<std::string> arguments) {
    // Built before fork(): between fork() and exec the child may only make async-signal-safe calls.
    std::vector<char *> argv;
    for (std::string &argument : arguments) {
        argv.push_back(argument.data());
    }
    argv.push_back(nullptr);

    const pid_t parent = getpid();
    const pid_t pid = fork();
    if (pid == 0) {
        // Own session, so a Ctrl-C meant for this process doesn't reach it: stop() stops it. But it must not outlive
        // this one, whose successor would start a second mission beside it.
        setsid();
        prctl(PR_SET_PDEATHSIG, SIGINT);
        if (getppid() == parent) {
            execv(argv[0], argv.data());
        }
        // _exit, not exit: atexit handlers and DDS state are the parent's.
        _exit(127);
    }
    return pid;
}

// The status of a child that has exited (and is now reaped) within `timeout`.
std::optional<int> wait_for_exit(const pid_t pid, const std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    int status = 0;
    while (waitpid(pid, &status, WNOHANG) == 0) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return std::nullopt;
        }
        std::this_thread::sleep_for(20ms);
    }
    return status;
}

}  // namespace

Supervisor::Supervisor(std::string executable, const std::filesystem::path &directory)
    : rclcpp::Node("mission_restart"), executable(std::move(executable)) {
    // By parent: the launch process that respawns this one finds the file again, and another launch, whose simulation
    // may well count the same seconds, does not.
    std::string space = get_namespace();
    std::ranges::replace(space, '/', '_');
    checkpoint = directory / ("sub_mission_" + std::to_string(getppid()) + space + ".json");
    chosen = std::filesystem::path(checkpoint).replace_extension(".yaml");

    parameters.declare(*this);
    recall();
    parameters.validate();
    if (access(this->executable.c_str(), X_OK) != 0) {
        throw std::invalid_argument("no mission executable at " + this->executable);
    }
    // In the water would be too late to find out.
    checked = files();
    if (!loads(parameters)) {
        throw std::invalid_argument("mission '" + parameters.mission + "' does not load: its log above says why");
    }

    // Deeper than the one latched state, so a kill and its release both arrive between two spins.
    const auto latched = rclcpp::QoS(10).transient_local();
    kill_subscription =
        create_subscription<std_msgs::msg::Bool>("kill_switch", latched, [this](const std_msgs::msg::Bool &msg) {
            if (msg.data && killed == false && child > 0) {
                // It ends by itself, unless it had yet to begin: then it would wait for the next release, with the
                // parameters of this one.
                stop();
                announce();
            }
            killed = msg.data;
        });
    reset_subscription = create_subscription<sub_control_interfaces::msg::PoseReset>(
        "control/pose_reset", latched, [this](const sub_control_interfaces::msg::PoseReset &msg) {
            if (msg.new_run) {
                release = rclcpp::Time(msg.header.stamp).nanoseconds();
            } else if (const auto saved = Checkpoint::load(checkpoint); saved && run == 0) {
                // Only the last reset is latched, and this one came in a run that is older than this process.
                release = saved->run;
            }
        });
    on_change = add_on_set_parameters_callback(
        [this](const std::vector<rclcpp::Parameter> &changes) { return change(changes); });
    using sub_mission_interfaces::msg::MissionStatus;
    status_publisher = create_publisher<MissionStatus>("mission/status", rclcpp::QoS(1).transient_local());
    status_subscription = create_subscription<MissionStatus>(
        "mission/status", latched, [this](const MissionStatus &msg, const rclcpp::MessageInfo &info) {
            if (*status_publisher == info.get_rmw_message_info().publisher_gid) {
                return;
            }
            // One that waits for the release, of which this process knows, hears nothing: DDS leaves one like that now
            // and then, and the one after it has a better chance. That is no sign of life, but it has started, and the
            // others hear within 5 s of that.
            const bool deaf = std::ranges::any_of(
                msg.warnings, [](const std::string &warning) { return warning.ends_with(RELEASE); });
            silence = deaf ? std::max<std::chrono::nanoseconds>(silence, 0s) : 0s;
        });
    announce();
}

void Supervisor::recall() {
    if (!std::filesystem::exists(chosen)) {
        return;
    }
    try {
        MissionParameters recalled = parameters;
        const auto list = rclcpp::parameters_from_map(rclcpp::parameter_map_from_yaml_file(chosen));
        for (const rclcpp::Parameter &parameter : list) {
            recalled.take(parameter);
        }
        recalled.validate();
        set_parameters_atomically(list);
        parameters = recalled;
        RCLCPP_WARN(get_logger(), "Started in place of one that died, with the parameters that were set in it.");
    } catch (const std::exception &error) {
        RCLCPP_ERROR(get_logger(), "What was set since the launch is lost, set it again: %s", error.what());
    }
}

void Supervisor::leave_behind(const std::function<void()> &save) const {
    try {
        save();
    } catch (const std::exception &error) {
        RCLCPP_WARN(get_logger(), "Should this process die, the next one will not know this: %s.", error.what());
    }
}

void Supervisor::announce() {
    sub_mission_interfaces::msg::MissionStatus msg;
    if (parameters.mission.empty()) {
        msg.warnings.emplace_back("no mission is chosen: a release does nothing");
        RCLCPP_INFO(get_logger(), "No mission is chosen: a release does nothing.");
    } else {
        RCLCPP_INFO(get_logger(), "The next release runs '%s' as %s.", parameters.mission.c_str(),
                    parameters.role.c_str());
    }
    msg.header.stamp = now();
    msg.state = sub_mission_interfaces::msg::MissionStatus::WAITING;
    msg.mission = parameters.mission;
    msg.role = parameters.role;
    msg.start_heading = static_cast<float>(parameters.start_heading);
    msg.time_left = static_cast<float>(parameters.run_time);
    status_publisher->publish(msg);
}

std::vector<std::string> Supervisor::command(const std::string &node, const std::vector<std::string> &with,
                                             const std::vector<std::string> &more) const {
    std::vector<std::string> arguments = {executable, "--ros-args", "-r", "__node:=" + node};
    if (const std::string space = get_namespace(); space != "/") {
        arguments.insert(arguments.end(), {"-r", "__ns:=" + space});
    }
    for (const auto &list : {with, more}) {
        arguments.insert(arguments.end(), list.begin(), list.end());
    }
    return arguments;
}

bool Supervisor::loads(const MissionParameters &with) const {
    if (with.mission.empty()) {
        return true;
    }
    MissionParameters quiet = with;
    quiet.groot_port = 0;
    const pid_t pid = spawn(command("sub_mission_check", quiet.arguments(), {"-p", "check:=true"}));
    if (pid < 0) {
        RCLCPP_WARN(get_logger(), "Mission '%s' was not checked: %s.", with.mission.c_str(), std::strerror(errno));
        return true;
    }
    const auto status = wait_for_exit(pid, starts_within);
    if (!status) {
        RCLCPP_WARN(get_logger(), "Mission '%s' was not checked: too slow.", with.mission.c_str());
        kill(pid, SIGKILL);
        waitpid(pid, nullptr, 0);
        return true;
    }
    return WIFEXITED(*status) && WEXITSTATUS(*status) == 0;
}

rcl_interfaces::msg::SetParametersResult Supervisor::change(const std::vector<rclcpp::Parameter> &changes) {
    MissionParameters changed = parameters;
    rcl_interfaces::msg::SetParametersResult result;
    result.successful = true;
    bool ours = false;
    for (const rclcpp::Parameter &parameter : changes) {
        ours = changed.take(parameter) || ours;
    }
    if (!ours) {
        return result;
    }
    try {
        changed.validate();
        if (changed.mission != parameters.mission && !loads(changed)) {
            throw std::invalid_argument("mission '" + changed.mission + "' does not load: restart's log says why");
        }
        parameters = changed;
        checked = files();
        announce();
        leave_behind([this] { replaceFile(chosen, parameters.yaml()); });
    } catch (const std::invalid_argument &error) {
        RCLCPP_ERROR(get_logger(), "%s. The next release still runs '%s' as %s.", error.what(),
                     parameters.mission.c_str(), parameters.role.c_str());
        result.successful = false;
        result.reason = error.what();
    }
    return result;
}

void Supervisor::step() {
    // A run that is older than this process may be over by a kill, so both must have been heard.
    if (release && killed) {
        begin(*std::exchange(release, std::nullopt));
    }
    end_if_it_hangs();
    look_after();
    if (child < 0 && !parameters.mission.empty() && std::chrono::steady_clock::now() >= next_look) {
        watch_files();
        next_look = std::chrono::steady_clock::now() + LOOK_EVERY;
    }
}

void Supervisor::begin(const std::int64_t stamp) {
    stop();
    run = stamp;
    relaunches = 0;
    died = false;
    // This process may be a new one, in the middle of a run the last one started.
    if (const auto saved = progress()) {
        if (saved->over || *killed) {
            RCLCPP_INFO(get_logger(), "This run is over: waiting for the next release.");
        } else {
            launch(saved);
        }
        return;
    }
    std::error_code error;
    std::filesystem::remove(checkpoint, error);
    if (parameters.mission.empty()) {
        RCLCPP_WARN(get_logger(), "Released, but no mission is chosen: nothing runs.");
        // For a successor of this process: what is chosen from now on is for the next release, not for this one.
        Checkpoint nothing;
        nothing.run = run;
        nothing.over = true;
        leave_behind([&] { nothing.save(checkpoint); });
        return;
    }
    RCLCPP_INFO(get_logger(), "Released: running '%s' as %s.", parameters.mission.c_str(), parameters.role.c_str());
    launch(std::nullopt);
}

std::optional<Checkpoint> Supervisor::progress() const {
    auto saved = Checkpoint::load(checkpoint);
    return saved && saved->run == run ? saved : std::nullopt;
}

void Supervisor::launch(const std::optional<Checkpoint> &from) {
    const std::string resume = from ? "true" : "false";
    const std::string sim_time = get_parameter("use_sim_time").as_bool() ? "true" : "false";
    // Named as common_launch.py names `mission` when it runs it directly.
    child = spawn(command(
        "sub_mission", from ? from->arguments : parameters.arguments(),
        {"-p", "checkpoint:=" + checkpoint.string(), "-p", "resume:=" + resume, "-p", "use_sim_time:=" + sim_time}));
    if (child < 0) {
        RCLCPP_ERROR(get_logger(), "No mission process: %s.", std::strerror(errno));
        died = true;
    }
    silence = hangs_after - starts_within;
}

void Supervisor::end_if_it_hangs() {
    // Every second it reports and saves its progress, under the lock that its ticks take too. Either will do: neither a
    // full disk nor a topic that does not get through is a reason to end it.
    std::error_code error;
    const auto saved = std::filesystem::last_write_time(checkpoint, error);
    if (!error && std::exchange(last_saved, saved) != saved) {
        silence = 0s;
    }
    const auto now = std::chrono::steady_clock::now();
    silence += std::min<std::chrono::nanoseconds>(now - std::exchange(last_step, now), LONGEST_STEP);
    // The last one is left alone, as there is none to follow it.
    if (child > 0 && silence > hangs_after && relaunches < MAX_RELAUNCHES) {
        RCLCPP_ERROR(get_logger(), "Mission process %d hangs, or hears nothing: ending it.", child);
        kill(child, SIGKILL);
        silence = 0s;
    }
}

void Supervisor::look_after() {
    int status = 0;
    const bool exited = child > 0 && waitpid(child, &status, WNOHANG) == child;
    if (exited) {
        const auto saved = progress();
        if (WIFSIGNALED(status)) {
            RCLCPP_ERROR(get_logger(), "Mission process %d was killed by signal %d (%s).", child, WTERMSIG(status),
                         strsignal(WTERMSIG(status)));
            // With the run over, as when it falls on its way out, there is nothing left to do.
            died = !saved || !saved->over;
        } else if (WEXITSTATUS(status) != 0) {
            RCLCPP_ERROR(get_logger(), "Mission process %d exited with status %d.", child, WEXITSTATUS(status));
            // Before the run began, as with a tree that does not load, the next one would do the same.
            died = saved && !saved->over;
        } else {
            RCLCPP_INFO(get_logger(), "Mission process %d exited.", child);
        }
        child = -1;
    }
    if (std::exchange(died, false) && !*killed) {  // a kill ends the run
        if (relaunches < MAX_RELAUNCHES) {
            ++relaunches;
            RCLCPP_WARN(get_logger(), "Starting the mission again (%d of %d).", relaunches, MAX_RELAUNCHES);
            launch(progress());
            return;
        }
        RCLCPP_ERROR(get_logger(), "The mission died %d times: giving up until the next release.", relaunches + 1);
    }
    if (exited) {
        announce();
    }
}

void Supervisor::stop() {
    if (child <= 0) {
        return;
    }
    RCLCPP_INFO(get_logger(), "Stopping mission process %d.", child);
    for (const auto &[signal, timeout] : {std::pair{SIGINT, 3s}, {SIGTERM, 2s}, {SIGKILL, 1s}}) {
        kill(child, signal);
        if (wait_for_exit(child, timeout)) {
            break;
        }
        RCLCPP_WARN(get_logger(), "Mission process %d did not exit after %s.", child, strsignal(signal));
    }
    child = -1;
}

void Supervisor::forget() {
    std::error_code error;
    std::filesystem::remove(checkpoint, error);
    std::filesystem::remove(chosen, error);
}

Supervisor::Files Supervisor::files() const {
    std::vector<std::string> paths = treeFiles();
    paths.push_back(resolveMissionPath(parameters.mission));
    Files found;
    for (const std::string &path : paths) {
        std::error_code error;
        found[path] = std::filesystem::last_write_time(path, error);
    }
    return found;
}

// sync-mission and editors change the trees between runs, and the next release takes them as they are.
void Supervisor::watch_files() {
    Files now = files();
    if (now == checked) {
        return;
    }
    checked = std::move(now);
    if (loads(parameters)) {
        RCLCPP_INFO(get_logger(), "The trees have changed, and '%s' loads.", parameters.mission.c_str());
    } else {
        RCLCPP_ERROR(get_logger(), "The trees have changed, and '%s' does not load: the next release would do nothing.",
                     parameters.mission.c_str());
    }
}
