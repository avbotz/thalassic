// sub_low against a pretend board on a pseudo-terminal: the protocol, stale commands, reconnecting, kills that nobody
// heard, the ESCs' start, the board's depth zero and the tubes.

#include <gtest/gtest.h>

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
#include <iterator>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rcl_interfaces/msg/log.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <sub_control_interfaces/msg/thruster_command.hpp>
#include <sub_driver_interfaces/srv/launch_torpedo.hpp>
#include <sub_driver_interfaces/srv/set_grabber.hpp>

#include "fake_device.hpp"
#include "sub_serial_drivers/serial_node.hpp"
#include "sub_serial_drivers/sub_low.hpp"

namespace maritime = sub_serial_drivers::maritime;
using namespace std::string_literals;
using sub_control_interfaces::msg::ThrusterCommand;
using sub_driver_interfaces::srv::LaunchTorpedo;
using sub_serial_drivers::SubLow;

using Commands = std::array<double, maritime::NUM_THRUSTERS>;
using Thrusts = std::array<float, maritime::NUM_THRUSTERS>;

constexpr std::uint8_t KILLED = 1 << 0;
constexpr std::uint8_t DEPTH_VALID = 1 << 1;
constexpr std::uint8_t ESC_INIT = 1 << 2;  // newer firmware only

void put_u32(std::string& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        out += static_cast<char>(value >> (8 * i));
    }
}

// A STATE frame's record: what comes between its delimiters.
std::string state_record(std::uint8_t flags, float depth, std::uint32_t uptime_ms, std::uint32_t stops = 0,
                         std::uint32_t rx_errors = 0, std::uint8_t protocol = maritime::PROTOCOL) {
    std::string body = {static_cast<char>(maritime::STATE), static_cast<char>(protocol), static_cast<char>(flags)};
    for (const std::uint32_t field : {std::bit_cast<std::uint32_t>(depth), uptime_ms, stops, rx_errors}) {
        put_u32(body, field);
    }
    return maritime::cobs_encode(body);
}

// The same, as the board sends it.
std::string state_frame(std::uint8_t flags, float depth, std::uint32_t uptime_ms,
                        std::uint8_t protocol = maritime::PROTOCOL) {
    return '\0' + state_record(flags, depth, uptime_ms, 0, 0, protocol) + '\0';
}

// The record of a frame sub_low sends.
std::string record_of(const std::string& frame) { return frame.substr(1, frame.size() - 2); }

// The commands in a THRUSTERS frame's record, if it is one.
std::optional<Thrusts> thrusts(const std::string& record) {
    const auto body = maritime::cobs_decode(record);
    if (!body || body->size() != 1 + 4 * maritime::NUM_THRUSTERS ||
        static_cast<std::uint8_t>((*body)[0]) != maritime::THRUSTERS) {
        return std::nullopt;
    }
    Thrusts commands{};
    for (size_t i = 0; i < commands.size(); ++i) {
        std::uint32_t bits = 0;
        for (size_t b = 0; b < 4; ++b) {
            bits |= static_cast<std::uint32_t>(static_cast<std::uint8_t>((*body)[1 + 4 * i + b])) << (8 * b);
        }
        commands[i] = std::bit_cast<float>(bits);
    }
    return commands;
}

std::function<bool(const std::string&)> thrusting(double value) {
    return [value](const std::string& record) {
        const auto commands = thrusts(record);
        return commands && std::ranges::all_of(*commands, [value](float c) { return c == static_cast<float>(value); });
    };
}

TEST(Maritime, Cobs) {
    // Wikipedia's examples.
    std::string ascending;
    for (int byte = 1; byte <= 0xFE; ++byte) {
        ascending += static_cast<char>(byte);
    }
    const std::vector<std::pair<std::string, std::string>> examples = {
        {"\x00"s, "\x01\x01"s},
        {"\x00\x00"s, "\x01\x01\x01"s},
        {"\x00\x11\x00"s, "\x01\x02\x11\x01"s},
        {"\x11\x22\x00\x33"s, "\x03\x11\x22\x02\x33"s},
        {"\x11\x22\x33\x44"s, "\x05\x11\x22\x33\x44"s},
        {"\x11\x00\x00\x00"s, "\x02\x11\x01\x01\x01"s},
        {ascending, "\xFF"s + ascending},
        {"\x00"s + ascending, "\x01\xFF"s + ascending},
        {ascending + "\xFF"s, "\xFF"s + ascending + "\x02\xFF"s},
    };
    for (const auto& [data, encoded] : examples) {
        EXPECT_EQ(maritime::cobs_encode(data), encoded);
        EXPECT_EQ(maritime::cobs_decode(encoded), data);
    }
    // Ends inside a block, or has a zero.
    for (const std::string& garbage : {"\x03\x11"s, "\x00"s, "\x03\x11\x00"s}) {
        EXPECT_FALSE(maritime::cobs_decode(garbage).has_value());
    }
}

TEST(Maritime, Frames) {
    // TORPEDO, torpedo 1, open.
    EXPECT_EQ(maritime::frame(maritime::TORPEDO, "\x01\x01"s), "\x00\x04\x02\x01\x01\x00"s);
    // GRABBER, 1.0f (closed), then 0.0f (open).
    EXPECT_EQ(maritime::grabber_frame(false), "\x00\x02\x04\x01\x03\x80\x3f\x00"s);
    EXPECT_EQ(maritime::grabber_frame(true), "\x00\x02\x04\x01\x01\x01\x01\x00"s);

    const std::string frame = maritime::thruster_frame({0.5, -0.5, 0.0, 0.25, 0.0, 0.0, 0.0, -0.125});
    ASSERT_TRUE(frame.starts_with('\0') && frame.ends_with('\0'));
    std::string body = "\x01"s;
    for (const std::uint32_t bits : {0x3F000000u, 0xBF000000u, 0u, 0x3E800000u, 0u, 0u, 0u, 0xBE000000u}) {
        put_u32(body, bits);
    }
    EXPECT_EQ(maritime::cobs_decode(record_of(frame)), body);
}

TEST(Maritime, SanitizeStopsNonFiniteAndClamps) {
    EXPECT_EQ(maritime::sanitize(std::nan("")), 0.0);
    EXPECT_EQ(maritime::sanitize(INFINITY), 0.0);
    EXPECT_EQ(maritime::sanitize(2.0), 1.0);
    EXPECT_EQ(maritime::sanitize(-2.0), -1.0);
    EXPECT_EQ(maritime::sanitize(0.75), 0.75);
}

TEST(Maritime, ParseState) {
    EXPECT_EQ(maritime::parse_state(state_record(KILLED | DEPTH_VALID, 0.5f, 123456, 3, 1)),
              (maritime::State{3, true, false, 0.5, 123456, 3, 1}));
    EXPECT_EQ(maritime::parse_state(state_record(0, 0.0f, 1000)),
              (maritime::State{3, false, false, std::nullopt, 1000, 0, 0}));
    EXPECT_EQ(maritime::parse_state(state_record(ESC_INIT, 0.0f, 1000)),
              (maritime::State{3, false, true, std::nullopt, 1000, 0, 0}));
    // A flag newer than this driver changes nothing.
    EXPECT_EQ(maritime::parse_state(state_record(KILLED | 1 << 7, 0.0f, 1000)),
              (maritime::State{3, true, false, std::nullopt, 1000, 0, 0}));
    // A depth that is not a number is no reading, but the rest stands.
    EXPECT_EQ(maritime::parse_state(state_record(DEPTH_VALID, NAN, 1000)),
              (maritime::State{3, false, false, std::nullopt, 1000, 0, 0}));
    // Another protocol's layout is unknown.
    EXPECT_EQ(maritime::parse_state(maritime::cobs_encode("\x81\x02\x05"s)),
              (maritime::State{2, false, false, std::nullopt, 0, 0, 0}));

    const std::string state = *maritime::cobs_decode(state_record(0, 0.0f, 1000));
    const std::string log = "[00:00:01.000,000] <err> main: " + std::string(100, 'x');
    for (const std::string& garbage :
         {maritime::cobs_encode("\x01"s + state.substr(1)), maritime::cobs_encode(state.substr(0, state.size() - 1)),
          maritime::cobs_encode(state + "\x00"s), maritime::cobs_encode("\x81"s), "\x05\x81"s, ""s, log}) {
        EXPECT_FALSE(maritime::parse_state(garbage).has_value());
    }
}

Commands all(double value) {
    Commands commands;
    commands.fill(value);
    return commands;
}

class SubLowTest : public ::testing::Test {
   protected:
    void start(const std::vector<rclcpp::Parameter>& overrides = {}) {
        rig = std::make_unique<Rig<SubLow>>(merged({{"device", board.path()},
                                                    {"reconnect_period", 0.1},
                                                    {"command_timeout", 0.5},
                                                    {"data_timeout", 30.0},
                                                    {"esc_startup", 0.0}},
                                                   overrides));
        publisher = rig->peer->create_publisher<ThrusterCommand>("control/thrusters", 10);
        kill_sub = rig->peer->create_subscription<std_msgs::msg::Bool>(
            "kill_switch", rclcpp::QoS(10).transient_local(),
            [this](const std_msgs::msg::Bool& msg) { kills.add(msg.data); });
        depth_sub = rig->peer->create_subscription<nav_msgs::msg::Odometry>(
            "odometry/depth", rclcpp::SensorDataQoS(),
            [this](const nav_msgs::msg::Odometry& msg) { heights.add(msg.pose.pose.position.z); });
        torpedoes = rig->peer->create_client<LaunchTorpedo>("launch_torpedo");
        // Connecting stops the thrusters first.
        ASSERT_TRUE(board.wait_for(STOP));
        connected();
        ASSERT_TRUE(eventually([this]() {
            return publisher->get_subscription_count() > 0 && depth_sub->get_publisher_count() > 0 &&
                   torpedoes->service_is_ready();
        }));
    }

    // The driver drops everything for SETTLE_TIME after connecting, then the first record, as the end of one cut off.
    void connected() {
        std::this_thread::sleep_for(sub_serial_drivers::SETTLE_TIME + 50ms);
        board.send("\0"s);
        board.clear();
    }

    // Where the driver keeps what it heard last, for one that takes its place.
    std::string memory() const {
        std::string device = board.path();
        std::ranges::replace(device, '/', '.');
        return std::format("/dev/shm/sub_low{}.{}", device, getuid());
    }

    // All that a crash leaves is that, which an orderly end removes. Another one starts.
    void crash() {
        const std::string left = memory();
        std::filesystem::create_hard_link(left, left + ".kept");
        TearDown();
        ASSERT_FALSE(std::filesystem::exists(left));
        std::filesystem::rename(left + ".kept", left);
        // The stop of the orderly end
        board.read_for(50ms);
        board.clear();
        start();
    }

    void command(const Commands& values, double age = 0.0) {
        ThrusterCommand msg;
        msg.header.stamp = rig->peer->now() - rclcpp::Duration::from_seconds(age);
        msg.command = values;
        publisher->publish(msg);
    }

    // Sends a state `period` of the board's time after the last one; the kill_switch published for it.
    bool state(std::uint8_t flags, float depth = 0.0f, std::uint32_t period = 100) {
        const size_t before = kills.size();
        board.send(state_frame(flags, depth, uptime_ms += period));
        EXPECT_TRUE(eventually([&]() { return kills.size() > before; }));
        return kills.items().back();
    }

    // Sends states with these depths; the height published for the last.
    double height(std::uint8_t flags, const std::vector<float>& depths) {
        for (const float depth : depths) {
            const size_t before = heights.size();
            state(flags | DEPTH_VALID, depth);
            EXPECT_TRUE(eventually([&]() { return heights.size() > before; }));
        }
        return heights.items().back();
    }

    // A kill cycle as older firmware does it at `depth` from its zero: a new zero at the release, reported released
    // OLD_ESC_INIT_MS later. The height published at the end.
    double old_release(float depth) {
        height(KILLED, std::vector<float>(12, depth));
        height(KILLED, std::vector<float>(8, 0.0f));
        return height(0, {0.0f});
    }

    std::future<LaunchTorpedo::Response::SharedPtr> launch(int id, bool open = true) {
        auto request = std::make_shared<LaunchTorpedo::Request>();
        request->torpedo_id = static_cast<std::uint8_t>(id);
        request->open = open;
        return std::move(torpedoes->async_send_request(request).future);
    }

    // As sub_control does at every kill that it hears of.
    void stop() {
        board.clear();
        command(all(0.0));
        EXPECT_TRUE(board.wait_for(STOP));
    }

    // What reaches the board of a command to thrust.
    bool thrusts_now() {
        board.clear();
        command(all(0.3));
        EXPECT_TRUE(board.wait_for([](const std::string& record) { return thrusts(record).has_value(); }));
        return std::ranges::any_of(sent(), thrusting(0.3));
    }

    // The records the driver has sent since the last clear(), less the empty ones between adjacent frames' delimiters.
    std::vector<std::string> sent() const {
        std::vector<std::string> records;
        std::ranges::copy_if(board.log(), std::back_inserter(records), [](const std::string& r) { return !r.empty(); });
        return records;
    }

    void TearDown() override {
        torpedoes.reset();
        depth_sub.reset();
        kill_sub.reset();
        publisher.reset();
        rig.reset();
    }

    const std::string STOP = record_of(maritime::thruster_frame({}));
    // TORPEDO or DROPPER, id, open.
    const std::string OPEN_0 = maritime::cobs_encode("\x02\x00\x01"s);
    const std::string OPEN_1 = maritime::cobs_encode("\x02\x01\x01"s);
    const std::string CLOSE_TUBES = maritime::cobs_encode("\x02\x00\x00"s);
    const std::string CLOSE_DROPPERS = maritime::cobs_encode("\x03\x00\x00"s);
    FakeDevice board{'\0'};
    std::unique_ptr<Rig<SubLow>> rig;
    rclcpp::Publisher<ThrusterCommand>::SharedPtr publisher;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr kill_sub;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr depth_sub;
    rclcpp::Client<LaunchTorpedo>::SharedPtr torpedoes;
    Inbox<bool> kills;
    Inbox<double> heights;
    std::uint32_t uptime_ms{60000};
};

// Depths on the way from one to another, no further apart than a vehicle moves between two states.
std::vector<float> between(float from, float to) {
    std::vector<float> depths;
    for (int i = 1; i <= 10; ++i) {
        depths.push_back(from + (to - from) * static_cast<float>(i) / 10.0f);
    }
    return depths;
}

TEST_F(SubLowTest, CommandsAreOneSanitizedFrame) {
    ASSERT_NO_FATAL_FAILURE(start());
    EXPECT_FALSE(state(0));
    command({0.2, -0.2, 0, 0, 0, 0, NAN, 9.0});
    ASSERT_TRUE(board.wait_for([](const std::string& record) { return thrusts(record).has_value(); }));
    const std::vector<std::string> records = sent();
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(thrusts(records[0]), (Thrusts{0.2f, -0.2f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f}));
}

TEST_F(SubLowTest, StaleCommandsAreIgnored) {
    ASSERT_NO_FATAL_FAILURE(start());
    EXPECT_FALSE(state(0));
    command(all(0.3), 2.0);
    board.read_for(300ms);
    EXPECT_TRUE(sent().empty());

    command(all(0.3));
    EXPECT_TRUE(board.wait_for(thrusting(0.3)));
}

TEST_F(SubLowTest, KillSwitchStatesArePublished) {
    ASSERT_NO_FATAL_FAILURE(start());
    board.send(state_frame(KILLED, 0.0f, 1000) + state_frame(0, 0.0f, 1200));
    EXPECT_TRUE(eventually([this]() { return kills.items() == std::vector<bool>{true, false}; }));
}

TEST_F(SubLowTest, ActuatorServices) {
    ASSERT_NO_FATAL_FAILURE(start());
    auto response = launch(1);
    EXPECT_TRUE(board.wait_for(OPEN_1));
    // Success means that the servo has moved.
    EXPECT_EQ(response.wait_for(700ms), std::future_status::timeout);
    ASSERT_EQ(response.wait_for(3s), std::future_status::ready);
    EXPECT_TRUE(response.get()->success);

    response = launch(2);
    ASSERT_EQ(response.wait_for(500ms), std::future_status::ready);
    EXPECT_FALSE(response.get()->success);

    using sub_driver_interfaces::srv::SetGrabber;
    const auto grabber = rig->peer->create_client<SetGrabber>("set_grabber");
    ASSERT_TRUE(grabber->wait_for_service(3s));
    auto grab = std::make_shared<SetGrabber::Request>();
    grab->open = false;
    auto grabbed = grabber->async_send_request(grab);
    ASSERT_EQ(grabbed.wait_for(3s), std::future_status::ready);
    EXPECT_TRUE(grabbed.get()->success);
    EXPECT_TRUE(board.wait_for(record_of(maritime::grabber_frame(false))));
}

TEST_F(SubLowTest, OlderFirmwareDoesNotWaitForTheEscsSoTheDriverDoes) {
    // It reports the release 0.75 s after it, so this leaves 1 s to wait.
    ASSERT_NO_FATAL_FAILURE(start({{"esc_startup", 1.75}}));
    EXPECT_TRUE(state(KILLED));
    stop();
    const auto released = std::chrono::steady_clock::now();
    EXPECT_TRUE(state(0));
    // An ESC that sees anything but neutral before it has armed never arms.
    board.clear();
    command(all(0.3));
    EXPECT_TRUE(board.wait_for(STOP));
    EXPECT_FALSE(std::ranges::any_of(sent(), thrusting(0.3)));
    ASSERT_TRUE(eventually([this]() { return !state(0); }));
    EXPECT_GE(std::chrono::steady_clock::now() - released, 1s);
    command(all(0.3));
    EXPECT_TRUE(board.wait_for(thrusting(0.3)));
    // Killed again, and stopped, at once.
    EXPECT_TRUE(state(KILLED));
    board.clear();
    command(all(0.3));
    EXPECT_TRUE(board.wait_for(STOP));
    EXPECT_FALSE(std::ranges::any_of(sent(), thrusting(0.3)));
}

TEST_F(SubLowTest, NewerFirmwareWaitsForTheEscsItself) {
    ASSERT_NO_FATAL_FAILURE(start({{"esc_startup", 1.0}}));
    EXPECT_TRUE(state(KILLED));
    EXPECT_TRUE(state(KILLED | ESC_INIT));
    std::this_thread::sleep_for(1s);
    // Nothing on top of what the board has waited since.
    EXPECT_FALSE(state(0));
}

TEST_F(SubLowTest, ADriverThatStartsAfterTheReleaseWaitsOnlyForTheBoard) {
    ASSERT_NO_FATAL_FAILURE(start({{"esc_startup", 5.0}}));
    EXPECT_FALSE(thrusts_now());
    EXPECT_FALSE(state(0));
    command(all(0.3));
    EXPECT_TRUE(board.wait_for(thrusting(0.3)));
}

TEST_F(SubLowTest, AMomentWithoutPowerIsNoKill) {
    ASSERT_NO_FATAL_FAILURE(start({{"esc_startup", 5.0}}));
    EXPECT_FALSE(state(0));
    // The board holds the thrusters at neutral; the run goes on.
    EXPECT_FALSE(state(ESC_INIT));
    EXPECT_FALSE(state(0));
}

TEST_F(SubLowTest, AfterASilenceThatMayHideAKillTheSwitchHasToBeCycled) {
    ASSERT_NO_FATAL_FAILURE(start());
    EXPECT_TRUE(state(KILLED));
    stop();
    EXPECT_TRUE(state(KILLED | ESC_INIT));
    EXPECT_FALSE(state(0));
    // A kill in this one would still show: the board says killed for 3 s after the release.
    EXPECT_FALSE(state(0, 0.0f, 2900));
    EXPECT_TRUE(thrusts_now());
    EXPECT_TRUE(state(0, 0.0f, 3000));
    EXPECT_TRUE(state(0));
    EXPECT_FALSE(thrusts_now());
    stop();
    // Nor does a bounce end it.
    EXPECT_TRUE(state(ESC_INIT));
    EXPECT_TRUE(state(KILLED));
    EXPECT_TRUE(state(KILLED | ESC_INIT));
    EXPECT_FALSE(state(0));
    EXPECT_TRUE(thrusts_now());
    // A release that nobody heard is no better.
    EXPECT_TRUE(state(KILLED));
    EXPECT_TRUE(state(0, 0.0f, 5000));
}

TEST_F(SubLowTest, OlderFirmwareHidesAKillInAShorterSilence) {
    ASSERT_NO_FATAL_FAILURE(start());
    EXPECT_TRUE(state(KILLED));
    EXPECT_FALSE(state(0));
    EXPECT_FALSE(state(0, 0.0f, 1900));
    EXPECT_TRUE(state(0, 0.0f, 2000));
}

TEST_F(SubLowTest, NoThrustAfterALongOutageBeforeTheBoardHasBeenHeard) {
    ASSERT_NO_FATAL_FAILURE(start());
    EXPECT_FALSE(state(0));
    board.unplug();
    std::this_thread::sleep_for(3s);
    board.plug();
    ASSERT_TRUE(board.wait_for(STOP));
    EXPECT_FALSE(thrusts_now());
    connected();
    // It has reset itself 2 s ago, and carries on: it would not if it had been killed since, and before that was no
    // time for it.
    uptime_ms = 2000;
    EXPECT_FALSE(state(ESC_INIT));
    EXPECT_TRUE(thrusts_now());
}

TEST_F(SubLowTest, NoThrustForOneThatHasNotHeardOfTheKill) {
    ASSERT_NO_FATAL_FAILURE(start());
    EXPECT_FALSE(state(0));
    EXPECT_TRUE(thrusts_now());
    // sub_control stands still from here
    EXPECT_TRUE(state(KILLED));
    EXPECT_TRUE(state(KILLED | ESC_INIT));
    EXPECT_FALSE(state(0));
    // to here, where it finds its pose old, but then goes on with what it was at.
    stop();
    EXPECT_FALSE(thrusts_now());
    EXPECT_FALSE(state(0));
    EXPECT_FALSE(thrusts_now());
    // The next kill it hears.
    EXPECT_TRUE(state(KILLED));
    stop();
    EXPECT_FALSE(state(0));
    EXPECT_TRUE(thrusts_now());
}

TEST_F(SubLowTest, OneThatTakesThePlaceOfACrashedOneKnowsHowLongNobodyListened) {
    ASSERT_NO_FATAL_FAILURE(start());
    EXPECT_TRUE(state(KILLED));
    stop();
    EXPECT_TRUE(state(KILLED | ESC_INIT));
    EXPECT_FALSE(state(0));
    ASSERT_NO_FATAL_FAILURE(crash());
    EXPECT_FALSE(thrusts_now());
    // Back in time, it goes on.
    EXPECT_FALSE(state(0, 0.0f, 2900));
    EXPECT_TRUE(thrusts_now());
    ASSERT_NO_FATAL_FAILURE(crash());
    EXPECT_TRUE(state(0, 0.0f, 3000));
    EXPECT_FALSE(thrusts_now());
    // Nor is it forgotten that the switch has to be cycled,
    ASSERT_NO_FATAL_FAILURE(crash());
    EXPECT_TRUE(state(0, 0.0f, 2000));
    // or that sub_control has not answered a kill.
    EXPECT_TRUE(state(KILLED));
    stop();
    EXPECT_FALSE(state(0));
    EXPECT_TRUE(state(KILLED));
    EXPECT_FALSE(state(0));
    ASSERT_NO_FATAL_FAILURE(crash());
    EXPECT_FALSE(state(0, 0.0f, 1900));
    EXPECT_FALSE(thrusts_now());
    // Once /dev/shm is full, what was last written there stands.
    std::filesystem::create_symlink("/dev/full", memory() + ".new");
    EXPECT_FALSE(state(0));
    ASSERT_NO_FATAL_FAILURE(crash());
    EXPECT_TRUE(state(0, 0.0f, 3000));
    std::filesystem::remove(memory() + ".new");
}

TEST_F(SubLowTest, AKillIsNotReportedAsAContactBounce) {
    ASSERT_NO_FATAL_FAILURE(start());
    Inbox<std::string> bounces;
    const auto subscription = rig->peer->create_subscription<rcl_interfaces::msg::Log>(
        "/rosout", rclcpp::RosoutQoS(), [&bounces](const rcl_interfaces::msg::Log& msg) {
            if (msg.msg.starts_with("the kill switch opened for a moment")) {
                bounces.add(msg.msg);
            }
        });
    ASSERT_TRUE(eventually([&]() { return subscription->get_publisher_count() > 0; }));
    state(0);
    // The board needs a quarter of a second to tell one from the other.
    for (const std::uint8_t flags : {ESC_INIT, ESC_INIT, ESC_INIT, ESC_INIT, KILLED, KILLED}) {
        state(flags);
    }
    EXPECT_FALSE(state(0));
    std::this_thread::sleep_for(100ms);
    EXPECT_EQ(bounces.size(), 0u);
    for (int i = 0; i < 30; ++i) {
        state(ESC_INIT);
    }
    EXPECT_TRUE(eventually([&]() { return bounces.size() > 0; }));
    EXPECT_FALSE(state(0));
    EXPECT_EQ(bounces.size(), 1u);
}

TEST_F(SubLowTest, DepthIsFromTheSurface) {
    ASSERT_NO_FATAL_FAILURE(start({{"depth_afloat", 0.12}}));
    EXPECT_NEAR(height(KILLED, {0.0f}), -0.12, 1e-6);
    // Afloat in a swell when it is released: the board's new zero is as good as the last.
    EXPECT_NEAR(old_release(0.08f), -0.12, 1e-6);
    EXPECT_NEAR(height(0, {1.0f}), -1.12, 1e-6);
}

TEST_F(SubLowTest, DepthIsBaseLinksAtAnyAttitude) {
    ASSERT_NO_FATAL_FAILURE(
        start({{"depth_afloat", 0.12}, {"depth_sensor_position", std::vector<double>{-0.34, 0.1, 0.19}}}));
    const auto odometry = rig->peer->create_publisher<nav_msgs::msg::Odometry>("odometry/filtered", 10);
    ASSERT_TRUE(eventually([&]() { return odometry->get_subscription_count() > 0; }));
    // How far the sensor is above base_link at an attitude (w, x, y, z) that the EKF gave `age` ago.
    const auto sensor_height = [&](const std::array<double, 4>& q, double age = 0.0) {
        nav_msgs::msg::Odometry msg;
        msg.header.stamp = rig->peer->now() - rclcpp::Duration::from_seconds(age);
        msg.pose.pose.orientation.w = q[0];
        msg.pose.pose.orientation.x = q[1];
        msg.pose.pose.orientation.y = q[2];
        msg.pose.pose.orientation.z = q[3];
        odometry->publish(msg);
        std::this_thread::sleep_for(50ms);
        return -1.12 - height(0, {1.0f});
    };
    // Level until something says otherwise.
    EXPECT_NEAR(height(0, {1.0f}), -1.12 - 0.19, 1e-6);
    // Nose down by 20 deg, which puts the sensor, aft, higher up; the heading does not matter.
    const double half = std::numbers::pi / 18.0;
    const double nose_down = 0.34 * std::sin(2.0 * half) + 0.19 * std::cos(2.0 * half);
    EXPECT_NEAR(sensor_height({std::cos(half), 0.0, std::sin(half), 0.0}), nose_down, 1e-6);
    EXPECT_NEAR(sensor_height({0.0, -std::sin(half), 0.0, std::cos(half)}), nose_down, 1e-6);
    // On its right side, and upside down.
    EXPECT_NEAR(sensor_height({std::sqrt(0.5), std::sqrt(0.5), 0.0, 0.0}), 0.1, 1e-6);
    EXPECT_NEAR(sensor_height({0.0, 1.0, 0.0, 0.0}), -0.19, 1e-6);
    // Not by an attitude from long ago, or none at all.
    EXPECT_NEAR(sensor_height({0.0, 1.0, 0.0, 0.0}, 1.0), 0.19, 1e-6);
    EXPECT_NEAR(sensor_height({NAN, 1.0, 0.0, 0.0}), 0.19, 1e-6);
}

TEST_F(SubLowTest, AReleaseUnderWaterDoesNotMoveTheSurface) {
    ASSERT_NO_FATAL_FAILURE(start());
    height(KILLED, std::vector<float>(12, 0.8f));
    // The board's zero moves to where it is.
    EXPECT_NEAR(height(KILLED, {0.0f}), -0.8, 1e-6);
    EXPECT_NEAR(height(KILLED, std::vector<float>(7, 0.0f)), -0.8, 1e-6);
    EXPECT_NEAR(height(0, {0.0f}), -0.8, 1e-6);
    EXPECT_NEAR(height(0, {0.2f}), -1.0, 1e-6);
    // The driver crashes.
    ASSERT_NO_FATAL_FAILURE(crash());
    uptime_ms += 1800;
    EXPECT_NEAR(height(0, {0.2f}), -1.0, 1e-6);
    // Again, a little higher: too small a step to stand out, but the zero has moved all the same.
    height(0, between(0.2f, -0.2f));
    EXPECT_NEAR(old_release(-0.2f), -0.6, 1e-6);
    // And at the surface, where the board is right.
    height(0, between(0.0f, -0.6f));
    EXPECT_NEAR(old_release(-0.6f), 0.0, 1e-6);
    EXPECT_NEAR(height(0, {1.0f}), -1.0, 1e-6);
}

TEST_F(SubLowTest, ABlipOfTheKillSwitchDoesNotMoveTheSurface) {
    ASSERT_NO_FATAL_FAILURE(start());
    height(0, {1.2f, 1.2f});
    // Older firmware has taken its new zero by the first state that says killed.
    EXPECT_NEAR(height(KILLED, {0.0f}), -1.2, 1e-6);
    EXPECT_NEAR(height(KILLED, std::vector<float>(7, 0.0f)), -1.2, 1e-6);
    EXPECT_NEAR(height(0, {0.0f}), -1.2, 1e-6);
}

TEST_F(SubLowTest, AWildDepthDoesNotMoveTheSurface) {
    ASSERT_NO_FATAL_FAILURE(start());
    height(KILLED, {0.0f, 0.0f, 0.0f, 3.0f});
    EXPECT_NEAR(height(KILLED, {0.0f}), 0.0, 1e-6);
    height(KILLED, {0.8f, 0.8f, 0.8f, 0.0f});
    EXPECT_NEAR(height(KILLED, {0.8f}), -0.8, 1e-6);
    height(KILLED, {-1.0f, 0.8f, 0.8f});
    // Nor a diver lifting it.
    EXPECT_NEAR(height(KILLED, {0.45f}), -0.45, 1e-6);
}

TEST_F(SubLowTest, AWildDepthInTheStateThatReportsTheReleaseCostsOnlyItself) {
    ASSERT_NO_FATAL_FAILURE(start());
    height(KILLED, std::vector<float>(12, 0.0f));
    height(0, {-1.0f});
    EXPECT_NEAR(height(0, {0.0f}), 0.0, 1e-6);
    // And with newer firmware.
    height(KILLED, {0.0f, 0.0f, 0.0f});
    height(KILLED | ESC_INIT, std::vector<float>(5, 0.0f));
    height(0, {-1.0f});
    EXPECT_NEAR(height(0, {0.0f}), 0.0, 1e-6);
}

TEST_F(SubLowTest, NewerFirmwareZeroesAsItReportsTheRelease) {
    ASSERT_NO_FATAL_FAILURE(start());
    // It powered up 1.2 m down, and has been counting from there.
    height(0, {1.2f});
    uptime_ms = 0;
    EXPECT_NEAR(height(KILLED, {0.0f}), -1.2, 1e-6);
    // Released at 1 m, within its reach of the old zero.
    height(KILLED | ESC_INIT, std::vector<float>(30, -0.2f));
    EXPECT_NEAR(height(0, {0.0f}), -1.0, 1e-6);
    // At the surface, 1 m above its zero.
    height(0, between(0.0f, -1.0f));
    height(KILLED | ESC_INIT, std::vector<float>(30, -1.0f));
    EXPECT_NEAR(height(0, {0.0f}), 0.0, 1e-6);
}

TEST_F(SubLowTest, ABoardRestartKeepsTheSurface) {
    ASSERT_NO_FATAL_FAILURE(start());
    height(0, {1.2f});
    // It lost its zero and took one where it was, without thrust and so on the way up since.
    uptime_ms = 0;
    EXPECT_NEAR(height(KILLED, {-0.3f}), -0.9, 1e-6);
    EXPECT_NEAR(height(KILLED, {-0.4f}), -0.8, 1e-6);
}

TEST_F(SubLowTest, AReleaseFromWhileTheBoardWasOutOfTouchKeepsTheSurface) {
    ASSERT_NO_FATAL_FAILURE(start());
    height(0, {1.2f});
    // It restarted, and older firmware has been killed and released by the time it is back: there is no depth from
    // before the zero it took then.
    uptime_ms = 1500;
    EXPECT_NEAR(height(KILLED, {0.0f, 0.0f, 0.0f}), -1.2, 1e-6);
    EXPECT_NEAR(height(0, {0.0f}), -1.2, 1e-6);
}

TEST_F(SubLowTest, ABoardThatCarriesOnAfterARestartHasKeptItsZero) {
    ASSERT_NO_FATAL_FAILURE(start());
    height(0, {1.2f});
    // Newer firmware after a watchdog reset, higher up by most of what it was deep.
    uptime_ms = 0;
    EXPECT_NEAR(height(ESC_INIT, {0.4f}), -0.4, 1e-6);
    // Killed before it was back.
    height(0, {1.2f});
    uptime_ms = 0;
    EXPECT_NEAR(height(KILLED, {1.1f}), -1.1, 1e-6);
}

TEST_F(SubLowTest, WhereTheVehicleWasLongAgoSaysNothingAboutTheZero) {
    ASSERT_NO_FATAL_FAILURE(start());
    // Released at the dock, after the link had been gone since it was under water.
    height(KILLED, std::vector<float>(12, 1.2f));
    uptime_ms += 6000;
    EXPECT_NEAR(height(0, {0.0f}), 0.0, 1e-6);
    // The board plugged in again there.
    height(0, {1.2f});
    board.unplug();
    std::this_thread::sleep_for(5100ms);
    board.plug();
    ASSERT_TRUE(board.wait_for(STOP));
    connected();
    uptime_ms = 0;
    EXPECT_NEAR(height(KILLED, {0.0f}), 0.0, 1e-6);
}

TEST_F(SubLowTest, Torpedo0GoesFirst) {
    ASSERT_NO_FATAL_FAILURE(start());
    // Killed for long enough to load it.
    state(KILLED);
    ASSERT_TRUE(board.wait_for(CLOSE_DROPPERS));
    board.clear();
    state(KILLED, 0.0f, 10000);
    state(0);
    auto response = launch(1);
    ASSERT_EQ(response.wait_for(500ms), std::future_status::ready);
    EXPECT_FALSE(response.get()->success);
    EXPECT_TRUE(launch(0).get()->success);
    board.read_for(50ms);
    EXPECT_EQ(sent(), std::vector<std::string>{OPEN_0});
    // Not while its servo is where the last shot left it, nor after the mission has closed it, nor after a kill too
    // short to load another.
    EXPECT_TRUE(launch(0, false).get()->success);
    state(KILLED);
    state(KILLED, 0.0f, 5000);
    state(0);
    EXPECT_TRUE(launch(1).get()->success);
}

TEST_F(SubLowTest, AKillClosesTheTubesAndDroppers) {
    ASSERT_NO_FATAL_FAILURE(start());
    state(0);
    auto response = launch(0);
    ASSERT_TRUE(board.wait_for(OPEN_0));
    EXPECT_TRUE(state(KILLED));
    EXPECT_TRUE(board.wait_for(CLOSE_TUBES));
    EXPECT_TRUE(board.wait_for(CLOSE_DROPPERS));
    ASSERT_EQ(response.wait_for(500ms), std::future_status::ready);
    EXPECT_FALSE(response.get()->success);
    // Once: a tube opened by hand to load it stays open.
    board.clear();
    response = launch(0);
    ASSERT_TRUE(board.wait_for(OPEN_0));
    state(KILLED);
    state(KILLED);
    board.read_for(50ms);
    EXPECT_EQ(sent(), std::vector<std::string>{OPEN_0});
    EXPECT_TRUE(response.get()->success);
}

TEST_F(SubLowTest, AServoCutOffFromTheBoardIsNoSuccess) {
    ASSERT_NO_FATAL_FAILURE(start());
    auto response = launch(0);
    ASSERT_TRUE(board.wait_for(OPEN_0));
    board.unplug();
    ASSERT_EQ(response.wait_for(900ms), std::future_status::ready);
    EXPECT_FALSE(response.get()->success);
}

TEST_F(SubLowTest, ReconnectsAfterTheLinkDrops) {
    ASSERT_NO_FATAL_FAILURE(start());
    EXPECT_FALSE(state(0));
    board.unplug();
    std::this_thread::sleep_for(1s);
    board.plug();
    // Reopened, and the thrusters stopped first. The run goes on as soon as the board says that it is released.
    ASSERT_TRUE(board.wait_for(STOP));
    EXPECT_FALSE(thrusts_now());
    connected();
    EXPECT_FALSE(state(0, 0.0f, 1500));
    EXPECT_TRUE(thrusts_now());
}

TEST_F(SubLowTest, WhatTheBoardKeptWhileClosedIsDropped) {
    ASSERT_NO_FATAL_FAILURE(start());
    board.unplug();
    board.plug();
    ASSERT_TRUE(board.wait_for(STOP));
    // States from before the open, delivered as soon as it happens.
    board.send(state_frame(0, 0.1f, 1000) + state_frame(0, 0.1f, 1200));
    connected();
    board.send(state_frame(KILLED, 0.1f, 1400));
    ASSERT_TRUE(eventually([this]() { return kills.size() == 1; }));
    std::this_thread::sleep_for(100ms);
    EXPECT_EQ(kills.items(), std::vector<bool>{true});
}

TEST_F(SubLowTest, DiagnosticsSayWhatIsWrongWithTheBoard) {
    using diagnostic_msgs::msg::DiagnosticArray;
    using diagnostic_msgs::msg::DiagnosticStatus;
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
    // The board's status, once states like `state` keep coming.
    const auto board_status = [&](const std::string& state, std::uint8_t level, const std::string& message) {
        return eventually(
            [&]() {
                board.send(state);
                const auto items = statuses.items();
                return !items.empty() && items.back().level == level && items.back().message.starts_with(message);
            },
            5s);
    };
    EXPECT_TRUE(board_status(state_frame(0, 0.0f, 1000, 2), DiagnosticStatus::ERROR, "the board speaks protocol 2"));
    EXPECT_TRUE(board_status(state_frame(0, 0.0f, 2000), DiagnosticStatus::OK, "released"));
    EXPECT_TRUE(board_status(state_frame(ESC_INIT, 0.0f, 3000), DiagnosticStatus::WARN, "no thrust"));
    // Out of touch until then
    EXPECT_TRUE(
        board_status(state_frame(0, 0.0f, 9000), DiagnosticStatus::ERROR, "killed, as the link was out for 6.0 s"));
    EXPECT_TRUE(board_status(state_frame(KILLED, 0.0f, 10000), DiagnosticStatus::OK, "killed"));
    EXPECT_TRUE(board_status(state_frame(0, 0.0f, 10050), DiagnosticStatus::ERROR, "no thrust: sub_control did not"));
    EXPECT_TRUE(board_status(state_frame(KILLED, 0.0f, 10060), DiagnosticStatus::WARN, "older firmware"));
    stop();
    // Released without a word about the ESCs
    EXPECT_TRUE(board_status(state_frame(0, 0.0f, 10100), DiagnosticStatus::WARN, "older firmware"));
    EXPECT_TRUE(board_status(state_frame(KILLED, 0.0f, 10200), DiagnosticStatus::WARN, "older firmware"));
    // Flashed since
    EXPECT_TRUE(board_status(state_frame(KILLED | ESC_INIT, 0.0f, 10300), DiagnosticStatus::OK, "released: the ESCs"));
    stop();
    // And no more than that
    EXPECT_TRUE(eventually(
        [&]() {
            board.send(state_frame(0, 0.0f, 10400));
            return statuses.items().back().message == "released";
        },
        5s));
}

TEST_F(SubLowTest, ASilentBoardIsReopened) {
    ASSERT_NO_FATAL_FAILURE(start({{"data_timeout", 0.3}}));
    // The board says nothing: the port is reopened, stopping the thrusters again.
    EXPECT_TRUE(board.wait_for(STOP));
}
