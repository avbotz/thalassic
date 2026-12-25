#pragma once

#include <chrono>
#include <string>
#include <string_view>

namespace sub_serial_drivers {

// A serial device in raw 8N1 mode at 115200 baud, which a USB CDC board does not care about.
class SerialPort {
   public:
    // Opens and locks `device`. Throws std::system_error.
    explicit SerialPort(const std::string& device);
    ~SerialPort();
    SerialPort(const SerialPort&) = delete;
    SerialPort& operator=(const SerialPort&) = delete;

    // Appends whatever has arrived to `buffer`. False once the device is gone (unplugged, reset).
    bool read(std::string& buffer);
    // Writes all of `data`, waiting up to `timeout` for the device to take it. False if it could not.
    bool write(std::string_view data, std::chrono::milliseconds timeout);

   private:
    int fd_{-1};
};

}  // namespace sub_serial_drivers
