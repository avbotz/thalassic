#pragma once

#include <chrono>
#include <string>
#include <string_view>

namespace sub_serial_drivers {

class SerialPort {
   public:
    // Throws std::system_error.
    explicit SerialPort(const std::string& device);
    ~SerialPort();
    SerialPort(const SerialPort&) = delete;
    SerialPort& operator=(const SerialPort&) = delete;

    // False once the device is gone.
    bool read(std::string& buffer);
    bool write(std::string_view data, std::chrono::milliseconds timeout);

   private:
    int fd_{-1};
};

}
