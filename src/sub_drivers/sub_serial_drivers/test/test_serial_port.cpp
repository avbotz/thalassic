#include <gtest/gtest.h>

#include <chrono>
#include <string>
#include <system_error>

#include "fake_device.hpp"
#include "sub_serial_drivers/serial_port.hpp"

using sub_serial_drivers::SerialPort;

// Two drivers on one board would each stop what the other starts.
TEST(SerialPort, HasOneOwnerAndIsASerialPort) {
    FakeDevice device;
    const SerialPort port(device.path());
    EXPECT_THROW(SerialPort(device.path()), std::system_error);
    EXPECT_THROW(SerialPort("/dev/null"), std::system_error);
    EXPECT_THROW(SerialPort("/nonexistent"), std::system_error);
}

TEST(SerialPort, DoesNotWaitForADeviceThatStopsReading) {
    FakeDevice device;
    SerialPort port(device.path());
    const auto began = std::chrono::steady_clock::now();
    EXPECT_FALSE(port.write(std::string(1 << 20, 'x'), 50ms));
    EXPECT_LT(std::chrono::steady_clock::now() - began, 1s);
}
