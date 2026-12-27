// sub_low against a pretend board on a pseudo-terminal, whose clock the tests set as they like. What matters is what
// reaches the board, and what the rest hears of it.

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <sub_control_interfaces/msg/thruster_command.hpp>
#include <sub_driver_interfaces/srv/launch_torpedo.hpp>
#include <sub_driver_interfaces/srv/set_dropper.hpp>
#include <sub_driver_interfaces/srv/set_grabber.hpp>

#include "fake_device.hpp"
#include "sub_serial_drivers/serial_node.hpp"
#include "sub_serial_drivers/sub_low.hpp"

namespace maritime = sub_serial_drivers::maritime;
using namespace std::string_literals;
using diagnostic_msgs::msg::DiagnosticArray;
using diagnostic_msgs::msg::DiagnosticStatus;
using nav_msgs::msg::Odometry;
using sub_control_interfaces::msg::ThrusterCommand;
using sub_driver_interfaces::srv::LaunchTorpedo;
using sub_driver_interfaces::srv::SetDropper;
using sub_driver_interfaces::srv::SetGrabber;
using sub_serial_drivers::SubLow;

using Commands = std::array<double, maritime::NUM_THRUSTERS>;

// The board's flags
constexpr std::uint8_t RELEASED = 0;
constexpr std::uint8_t KILLED = 1 << 0;
constexpr std::uint8_t DEPTH_VALID = 1 << 1;
constexpr std::uint8_t ESC_INIT = 1 << 2;

namespace {

Commands all(double value) {
    Commands commands;
    commands.fill(value);
    return commands;
}

std::string u32(std::uint32_t value) {
    std::string bytes;
    for (int i = 0; i < 4; ++i) {
        bytes += static_cast<char>(value >> (8 * i));
    }
    return bytes;
}

std::string f32(double value) { return u32(std::bit_cast<std::uint32_t>(static_cast<float>(value))); }

// What the board sends, before its framing.
std::string state_body(std::uint8_t flags, double depth, std::uint32_t uptime_ms,
                       std::uint8_t protocol = maritime::PROTOCOL) {
    return "\x81"s + static_cast<char>(protocol) + static_cast<char>(flags) + f32(depth) + u32(uptime_ms) + u32(0) +
           u32(0);
}

std::string framed(const std::string& body) { return '\0' + maritime::cobs_encode(body) + '\0'; }

}  // namespace

// The protocol, against Wikipedia's examples of COBS and the firmware's own description of its frames.
TEST(Wire, FramesAreWhatTheBoardExpects) {
    std::string ascending;
    for (int byte = 1; byte <= 0xFE; ++byte) {
        ascending += static_cast<char>(byte);
    }
    const std::vector<std::pair<std::string, std::string>> examples = {
        {"\x00"s, "\x01\x01"s},
        {"\x00\x11\x00"s, "\x01\x02\x11\x01"s},
        {"\x11\x22\x00\x33"s, "\x03\x11\x22\x02\x33"s},
        {"\x11\x00\x00\x00"s, "\x02\x11\x01\x01\x01"s},
        {ascending, "\xFF"s + ascending},
        {ascending + "\xFF"s, "\xFF"s + ascending + "\x02\xFF"s},
    };
    for (const auto& [data, encoded] : examples) {
        EXPECT_EQ(maritime::cobs_encode(data), encoded);
        EXPECT_EQ(maritime::cobs_decode(encoded), data);
    }
    EXPECT_EQ(maritime::frame(maritime::TORPEDO, "\x01\x01"s), "\x00\x04\x02\x01\x01\x00"s);
    EXPECT_EQ(maritime::grabber_frame(false), "\x00\x02\x04\x01\x03\x80\x3f\x00"s);  // 1.0f
    EXPECT_EQ(maritime::thruster_frame(all(0.5)),
              framed("\x01"s + f32(0.5) + f32(0.5) + f32(0.5) + f32(0.5) + f32(0.5) + f32(0.5) + f32(0.5) + f32(0.5)));
}

class SubLowTest : public ::testing::Test {
   protected:
    void start(const std::vector<rclcpp::Parameter>& overrides = {}) {
        rig = std::make_unique<Rig<SubLow>>(merged({{"device", board.path()},
                                                    {"reconnect_period", 0.1},
                                                    {"command_timeout", 0.5},
                                                    {"depth_z_variance", 0.0004},
                                                    {"data_timeout", 30.0}},
                                                   overrides));
        const auto& peer = rig->peer;
        thrusters = peer->create_publisher<ThrusterCommand>("control/thrusters", 10);
        odometry = peer->create_publisher<Odometry>("odometry/filtered", 10);
        kill_sub = peer->create_subscription<std_msgs::msg::Bool>(
            "kill_switch", rclcpp::QoS(10).transient_local(),
            [this](const std_msgs::msg::Bool& msg) { kills.add(msg.data); });
        depth_sub =
            peer->create_subscription<Odometry>("odometry/depth", rclcpp::SensorDataQoS(), [this](const Odometry& msg) {
                heights.add(msg.pose.pose.position.z);
                EXPECT_EQ(msg.pose.covariance[14], 0.0004) << "the variance of z, by which the EKF takes it up";
                EXPECT_EQ(msg.header.frame_id + " " + msg.child_frame_id, "odom base_link");
            });
        torpedoes = peer->create_client<LaunchTorpedo>("launch_torpedo");
        droppers = peer->create_client<SetDropper>("set_dropper");
        grabber = peer->create_client<SetGrabber>("set_grabber");
        ASSERT_TRUE(board.wait_for(STOP)) << "connecting does not stop the thrusters first";
        settle();
        ASSERT_TRUE(eventually([this]() {
            return thrusters->get_subscription_count() > 0 && odometry->get_subscription_count() > 0 &&
                   kill_sub->get_publisher_count() > 0 && depth_sub->get_publisher_count() > 0 &&
                   torpedoes->service_is_ready() && droppers->service_is_ready() && grabber->service_is_ready();
        }));
    }

    // The driver drops what comes for SETTLE_TIME after connecting, then the first record, as the end of one cut off.
    void settle() {
        std::this_thread::sleep_for(sub_serial_drivers::SETTLE_TIME + 50ms);
        board.send("\0"s);
        board.clear();
    }

    void TearDown() override {
        grabber.reset();
        droppers.reset();
        torpedoes.reset();
        depth_sub.reset();
        kill_sub.reset();
        odometry.reset();
        thrusters.reset();
        rig.reset();
    }

    // All that a crash leaves is what the driver keeps in RAM, which an orderly end removes. Another one starts.
    void crash() {
        std::string device = board.path();
        std::ranges::replace(device, '/', '.');
        const std::string memory = std::format("/dev/shm/sub_low{}.{}", device, getuid());
        std::filesystem::create_hard_link(memory, memory + ".kept");
        TearDown();
        ASSERT_FALSE(std::filesystem::exists(memory));
        std::filesystem::rename(memory + ".kept", memory);
        board.read_for(20ms);  // the orderly end's stop
        board.clear();
        start();
    }

    void unplug(std::chrono::milliseconds duration) {
        board.unplug();
        std::this_thread::sleep_for(duration);
        board.plug();
        ASSERT_TRUE(board.wait_for(STOP));
    }

    // The board says how it is, `period` ms of its time after the last time; the kill_switch published for it.
    bool state(std::uint8_t flags, std::uint32_t period = 100) {
        const size_t before = kills.size();
        board.send(framed(state_body(flags, 0.0, uptime_ms += period)));
        EXPECT_TRUE(eventually([&]() { return kills.size() > before; }));
        return kills.items().back();
    }
    // The height published for the last of these depths.
    double height(std::uint8_t flags, const std::vector<double>& depths) {
        for (const double depth : depths) {
            const size_t before = heights.size();
            board.send(framed(state_body(flags | DEPTH_VALID, depth, uptime_ms += 100)));
            EXPECT_TRUE(eventually([&]() { return heights.size() > before; }));
        }
        return heights.items().back();
    }

    void command(const Commands& values, double age = 0.0) {
        ThrusterCommand msg;
        msg.header.stamp = rig->peer->now() - rclcpp::Duration::from_seconds(age);
        msg.command = values;
        thrusters->publish(msg);
    }
    // As sub_control does at every kill that it hears of.
    void stop() {
        board.clear();
        command(all(0.0));
        EXPECT_TRUE(board.wait_for(STOP));
    }
    // Whether a command to thrust reaches the board as one, and not as a stop.
    bool thrusts() {
        board.clear();
        command(all(0.3));
        const std::string thrust = record(maritime::thruster_frame(all(0.3)));
        EXPECT_TRUE(board.wait_for([&](const std::string& r) { return r == thrust || r == STOP; }));
        return std::ranges::find(board.log(), thrust) != board.log().end();
    }

    template <class Service>
    auto call(const std::shared_ptr<rclcpp::Client<Service>>& client, const typename Service::Request& request) {
        return client->async_send_request(std::make_shared<typename Service::Request>(request)).future.share();
    }
    auto launch(std::uint8_t id, bool open = true) {
        LaunchTorpedo::Request request;
        request.torpedo_id = id;
        request.open = open;
        return call(torpedoes, request);
    }

    static std::string record(const std::string& frame) { return frame.substr(1, frame.size() - 2); }
    static std::string servo(std::uint8_t type, char id, char open) {
        return record(maritime::frame(type, std::string{id, open}));
    }

    const std::string STOP = record(maritime::thruster_frame({}));
    FakeDevice board{'\0'};
    std::uint32_t uptime_ms{60000};
    std::unique_ptr<Rig<SubLow>> rig;
    rclcpp::Publisher<ThrusterCommand>::SharedPtr thrusters;
    rclcpp::Publisher<Odometry>::SharedPtr odometry;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr kill_sub;
    rclcpp::Subscription<Odometry>::SharedPtr depth_sub;
    rclcpp::Client<LaunchTorpedo>::SharedPtr torpedoes;
    rclcpp::Client<SetDropper>::SharedPtr droppers;
    rclcpp::Client<SetGrabber>::SharedPtr grabber;
    Inbox<bool> kills;
    Inbox<double> heights;
};

// --- When a propeller may turn

// Somebody may be at the propellers after a kill, and after a silence of 3 s that may have hidden one. The rule,
// against the driver, through anything that can happen:
struct Rule {
    bool killed{false};
    bool unsure{false};    // a kill may have gone by unheard; only the next one ends that
    bool answered{true};   // sub_control has said stop since the kill began: it knows of it
    bool in_touch{false};  // this driver has heard the board

    void heard(bool board_killed, std::uint32_t silence_ms) {
        in_touch = true;
        unsure = !board_killed && (unsure || silence_ms >= 3000);
        const bool now = board_killed || unsure;
        answered = answered && (!now || killed);
        killed = now;
    }
    void stopped() { answered = answered || killed; }
    bool may_turn() const { return in_touch && !killed && answered; }
};

TEST_F(SubLowTest, ThrustReachesTheBoardOnlyWhenNobodyCanBeAtThePropellers) {
    ASSERT_NO_FATAL_FAILURE(start());
    std::mt19937 random(3);
    const auto one_in = [&](int n) { return std::uniform_int_distribution(1, n)(random) == 1; };
    Rule rule;
    std::string story;
    EXPECT_EQ(thrusts(), rule.may_turn());
    state(RELEASED);
    rule.heard(false, 0);
    bool on = false;  // the board's kill switch
    for (int k = 0; k < 150 && !HasFailure(); ++k) {
        if (one_in(12)) {
            // The driver keeps what it knows whenever the board speaks, ten times a second.
            rule.heard(on, 100);
            state(on ? KILLED : RELEASED);
            ASSERT_NO_FATAL_FAILURE(crash());
            rule.in_touch = false;
            story += "crash ";
        } else if (one_in(3)) {
            stop();
            rule.stopped();
            story += "stop ";
        } else {
            on = one_in(3) ? !on : on;
            const std::uint32_t silence = one_in(5) ? 3000 : one_in(4) ? 2900 : 100;
            const std::uint8_t flags = (on ? KILLED : RELEASED) | (one_in(3) ? ESC_INIT : 0);
            rule.heard(on, silence);
            story +=
                std::format("{}{} ", on ? "killed" : "released", silence > 100 ? std::format("({})", silence) : "");
            EXPECT_EQ(state(flags, silence), rule.killed) << story;
        }
        EXPECT_EQ(thrusts(), rule.may_turn()) << story;
    }
}

TEST_F(SubLowTest, AfterTheLinkWasGoneOnlyTheBoardCanAllowThrustAgain) {
    ASSERT_NO_FATAL_FAILURE(start());
    EXPECT_FALSE(state(RELEASED));
    // For a moment, then for longer than a kill and a release take
    for (const auto& [gone, uptime] : {std::pair{200ms, uptime_ms + 300}, {3000ms, 2000U}}) {
        ASSERT_NO_FATAL_FAILURE(unplug(gone));
        EXPECT_FALSE(thrusts());
        // What it had sent before is old, and dropped.
        board.send(framed(state_body(KILLED, 0.0, uptime)));
        settle();
        EXPECT_FALSE(thrusts());
        // The second time it has reset itself 2 s ago and carries on, which it would not had it been killed since.
        uptime_ms = uptime;
        EXPECT_FALSE(state(ESC_INIT));
        EXPECT_TRUE(thrusts());
    }
}

TEST_F(SubLowTest, ABoardOfAnotherProtocolGetsNoThrustAndSaysNothingToAnybody) {
    ASSERT_NO_FATAL_FAILURE(start());
    state(RELEASED);
    ASSERT_TRUE(thrusts());
    const size_t before = kills.size();
    board.send(framed(state_body(RELEASED, 0.0, uptime_ms += 100, 3)));
    EXPECT_TRUE(eventually([this]() { return !thrusts(); }));
    EXPECT_FALSE(launch(0).get()->success);
    EXPECT_EQ(kills.size(), before);
}

TEST_F(SubLowTest, CommandsArriveAsTheyAreIfTheyAreNumbersAndNew) {
    ASSERT_NO_FATAL_FAILURE(start());
    state(RELEASED);
    command(all(0.9), 2.0);  // delayed on the way: the next has to be the first to get through
    command({0.2, -0.2, 0.0, 1.0, NAN, INFINITY, 9.0, -9.0});
    EXPECT_TRUE(board.wait_for(record(maritime::thruster_frame({0.2, -0.2, 0.0, 1.0, 0.0, 0.0, 1.0, -1.0}))));
    EXPECT_EQ(std::ranges::count(board.log(), record(maritime::thruster_frame(all(0.9)))), 0);
}

// --- What it hears

TEST_F(SubLowTest, NothingElseOnTheWireIsTakenForAState) {
    ASSERT_NO_FATAL_FAILURE(start());
    std::mt19937 random(4);
    const std::string whole = state_body(KILLED | DEPTH_VALID, 9.0, 1);
    std::vector<double> sent;
    std::string wire;
    for (int k = 0; k < 200; ++k) {
        const size_t cut = std::uniform_int_distribution<size_t>(0, whole.size() - 1)(random);
        const std::vector<std::string> noise = {
            framed(whole.substr(0, cut)),                               // too short
            framed(whole + "x"),                                        // too long
            framed("\x82"s + whole.substr(1)),                          // of another kind
            '\0' + maritime::cobs_encode(whole).substr(0, cut) + '\0',  // cut off
            "[00:00:01.000] <err> main: "s + std::string(3 * cut, 'x') + '\0',
            std::string(cut, '\0'),
            std::string(600, 'y') + '\0',  // longer than any
        };
        wire += noise[k % noise.size()];
        sent.push_back(-0.01 * (k + 1));
        wire += framed(state_body(DEPTH_VALID, 0.01 * (k + 1), uptime_ms += 100));
        if (k % 4 == 3) {  // no more than the subscription holds
            board.send(std::exchange(wire, ""));
            ASSERT_TRUE(eventually([&]() { return heights.size() >= sent.size(); })) << k;
        }
    }
    const std::vector<double> heard = heights.items();
    ASSERT_EQ(heard.size(), sent.size());
    for (size_t k = 0; k < sent.size(); ++k) {
        EXPECT_NEAR(heard[k], sent[k], 1e-6);
    }
    EXPECT_EQ(std::ranges::count(kills.items(), true), 0);
}

TEST_F(SubLowTest, DepthIsThatOfTheVehicleAtAnyAttitude) {
    const std::array<double, 3> sensor{-0.34, 0.1, 0.19};
    ASSERT_NO_FATAL_FAILURE(
        start({{"depth_afloat", 0.12}, {"depth_sensor_position", std::vector<double>(sensor.begin(), sensor.end())}}));
    const auto becomes = [&](double expected) {
        return eventually([&]() { return std::abs(height(RELEASED, {1.0}) - expected) < 1e-5; }, 1s);
    };
    const double level = -1.12 - sensor[2];
    EXPECT_TRUE(becomes(level)) << "without any attitude";
    std::mt19937 random(5);
    std::normal_distribution<double> number;
    for (int k = 0; k < 12; ++k) {
        std::array<double, 4> q{number(random), number(random), number(random), number(random)};
        const double norm = std::hypot(std::hypot(q[0], q[1]), std::hypot(q[2], q[3]));
        std::ranges::transform(q, q.begin(), [&](double v) { return v / norm; });
        const auto& [w, x, y, z] = q;
        // v + 2 u x (u x v + w v), of which z
        const std::array<double, 3> t{y * sensor[2] - z * sensor[1] + w * sensor[0],
                                      z * sensor[0] - x * sensor[2] + w * sensor[1],
                                      x * sensor[1] - y * sensor[0] + w * sensor[2]};
        const double up = sensor[2] + 2.0 * (x * t[1] - y * t[0]);
        Odometry msg;
        msg.header.stamp = rig->peer->now();
        msg.pose.pose.orientation.w = w;
        msg.pose.pose.orientation.x = x;
        msg.pose.pose.orientation.y = y;
        msg.pose.pose.orientation.z = z;
        odometry->publish(msg);
        EXPECT_TRUE(becomes(-1.12 - up)) << k;
    }
    // The last attitude is soon too old to go by.
    EXPECT_TRUE(eventually([&]() { return std::abs(height(RELEASED, {1.0}) - level) < 1e-5; }, 2s));
}

// The board counts from where it was when it started, or was released, even if that was under water.
TEST_F(SubLowTest, DepthIsFromTheSurfaceWhereverTheBoardHasItsZero) {
    ASSERT_NO_FATAL_FAILURE(start());
    height(RELEASED, {1.2});
    // It restarts and carries on, or was killed meanwhile: it has kept its zero.
    uptime_ms = 0;
    EXPECT_NEAR(height(ESC_INIT, {0.4}), -0.4, 1e-6);
    height(RELEASED, {0.8, 1.2});
    uptime_ms = 0;
    EXPECT_NEAR(height(KILLED, {1.1}), -1.1, 1e-6);
    height(KILLED, {1.1});
    // It takes a new one 1.1 m down, and rises.
    uptime_ms = 0;
    EXPECT_NEAR(height(KILLED, {-0.2}), -0.9, 1e-6);
    EXPECT_NEAR(height(KILLED, {-0.3}), -0.8, 1e-6);
    // The release there gives it another, 0.8 m down; one at the surface puts it right.
    EXPECT_NEAR(height(RELEASED, {0.0}), -0.8, 1e-6);
    height(RELEASED, {-0.2, -0.4, -0.6, -0.8});
    height(KILLED | ESC_INIT, {-0.8});
    EXPECT_NEAR(height(RELEASED, {0.0}), 0.0, 1e-6);
}

// --- Its servos

TEST_F(SubLowTest, EachServoIsMovedAsAskedAndSaysSoOnceItHas) {
    ASSERT_NO_FATAL_FAILURE(start());
    state(RELEASED);
    struct Move {
        std::function<std::shared_future<bool>()> ask;
        std::string expected;
    };
    const auto torpedo = [this](std::uint8_t id, bool open) {
        return std::async(std::launch::deferred, [answer = launch(id, open)]() { return answer.get()->success; })
            .share();
    };
    const auto dropper = [this](std::uint8_t id, bool open) {
        SetDropper::Request request;
        request.dropper_id = id;
        request.open = open;
        return std::async(std::launch::deferred, [answer = call(droppers, request)]() { return answer.get()->success; })
            .share();
    };
    const auto grab = [this](bool open) {
        SetGrabber::Request request;
        request.open = open;
        return std::async(std::launch::deferred, [answer = call(grabber, request)]() { return answer.get()->success; })
            .share();
    };
    // All at once, as each takes a second
    const std::vector<Move> moves = {
        {[&]() { return torpedo(0, true); }, servo(maritime::TORPEDO, 0, 1)},
        {[&]() { return dropper(0, true); }, servo(maritime::DROPPER, 0, 1)},
        {[&]() { return dropper(1, false); }, servo(maritime::DROPPER, 1, 0)},
        {[&]() { return grab(true); }, record(maritime::grabber_frame(true))},
    };
    const auto began = std::chrono::steady_clock::now();
    std::vector<std::shared_future<bool>> answers;
    for (const Move& move : moves) {
        answers.push_back(move.ask());
        EXPECT_TRUE(board.wait_for(move.expected));
    }
    for (const auto& answer : answers) {
        EXPECT_TRUE(answer.get());
    }
    EXPECT_GT(std::chrono::steady_clock::now() - began, 900ms) << "it cannot have moved yet";
    // There are two of each.
    EXPECT_FALSE(torpedo(2, true).get());
    EXPECT_FALSE(dropper(2, true).get());
}

TEST_F(SubLowTest, AServoThatAKillOrABrokenLinkStopsIsNoSuccess) {
    ASSERT_NO_FATAL_FAILURE(start());
    state(RELEASED);
    auto answer = launch(0);
    ASSERT_TRUE(board.wait_for(servo(maritime::TORPEDO, 0, 1)));
    EXPECT_TRUE(state(KILLED));
    EXPECT_FALSE(answer.get()->success);
    // The kill closes everything, once: a tube that is opened by hand to load it stays open.
    EXPECT_TRUE(board.wait_for(servo(maritime::TORPEDO, 0, 0)));
    EXPECT_TRUE(board.wait_for(servo(maritime::DROPPER, 0, 0)));
    board.clear();
    answer = launch(0);
    ASSERT_TRUE(board.wait_for(servo(maritime::TORPEDO, 0, 1)));
    state(KILLED);
    board.read_for(20ms);
    EXPECT_EQ(std::ranges::count(board.log(), servo(maritime::TORPEDO, 0, 0)), 0);
    board.unplug();
    EXPECT_FALSE(answer.get()->success);
}

// One servo serves both tubes, and passes tube 0 on its way to tube 1.
TEST_F(SubLowTest, Torpedo1DoesNotTakeTorpedo0WithIt) {
    ASSERT_NO_FATAL_FAILURE(start());
    state(KILLED);
    state(KILLED, 5000);  // too short to load one
    state(RELEASED);
    EXPECT_TRUE(launch(1).get()->success);
    state(KILLED);
    state(KILLED, 10000);
    state(RELEASED);
    board.read_for(20ms);
    board.clear();
    EXPECT_FALSE(launch(1).get()->success);
    board.read_for(20ms);
    EXPECT_EQ(std::ranges::count(board.log(), servo(maritime::TORPEDO, 1, 1)), 0);
    EXPECT_TRUE(launch(0).get()->success);
    EXPECT_TRUE(launch(0, false).get()->success);
    EXPECT_TRUE(launch(1).get()->success);
}

// --- What it says

TEST_F(SubLowTest, DiagnosticsSayWhatIsWrongWithTheBoard) {
    ASSERT_NO_FATAL_FAILURE(start());
    Inbox<DiagnosticStatus> statuses;
    const auto subscription =
        rig->peer->create_subscription<DiagnosticArray>("/diagnostics", 10, [&statuses](const DiagnosticArray& msg) {
            for (const DiagnosticStatus& status : msg.status) {
                if (status.name.ends_with(": board")) {
                    statuses.add(status);
                }
            }
        });
    struct Case {
        std::uint8_t flags, protocol;
        std::uint32_t uptime_ms;
        std::uint8_t level;
        std::string says;
    };
    for (const Case& c : {
             Case{RELEASED, 3, 1000, DiagnosticStatus::ERROR, "the board speaks protocol 3"},
             Case{RELEASED, maritime::PROTOCOL, 2000, DiagnosticStatus::OK, "released"},
             Case{RELEASED, maritime::PROTOCOL, 9000, DiagnosticStatus::ERROR, "killed, as the link was out for 7.0 s"},
             Case{KILLED, maritime::PROTOCOL, 9100, DiagnosticStatus::OK, "killed"},
             Case{RELEASED, maritime::PROTOCOL, 9200, DiagnosticStatus::ERROR, "no thrust: sub_control did not"},
         }) {
        EXPECT_TRUE(eventually(
            [&]() {
                board.send(framed(state_body(c.flags, 0.0, c.uptime_ms, c.protocol)));
                const auto items = statuses.items();
                return !items.empty() && items.back().level == c.level && items.back().message.starts_with(c.says);
            },
            5s))
            << c.says;
    }
}

TEST_F(SubLowTest, OnlyABoardThatSaysNothingUsefulIsConnectedToAgain) {
    ASSERT_NO_FATAL_FAILURE(start({{"data_timeout", 0.4}}));
    const auto stopped = [this](const std::string& says) {  // which is how it begins, each time
        board.clear();
        for (int k = 0; k < 16 && std::ranges::find(board.log(), STOP) == board.log().end(); ++k) {
            board.send(says.empty() ? framed(state_body(RELEASED, 0.0, uptime_ms += 100)) : says);
            board.read_for(50ms);
        }
        return std::ranges::find(board.log(), STOP) != board.log().end();
    };
    EXPECT_FALSE(stopped(""));
    EXPECT_TRUE(stopped("[00:00:01.000] <err> main: no sensor\0"s));
}
