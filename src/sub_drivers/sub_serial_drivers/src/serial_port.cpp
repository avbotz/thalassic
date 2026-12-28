#include "sub_serial_drivers/serial_port.hpp"

#include <fcntl.h>
#include <linux/serial.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/types.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <format>
#include <system_error>
#include <thread>

using namespace std::chrono_literals;

namespace sub_serial_drivers {
namespace {

constexpr auto DRAIN_TIMEOUT = 50ms;

[[noreturn]] void fail(const char* what, const std::string& device) {
    throw std::system_error(errno, std::generic_category(), std::format("{} {}", what, device));
}

}

SerialPort::SerialPort(const std::string& device) {
    fd_ = ::open(device.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (fd_ < 0) {
        fail("cannot open", device);
    }

    try {
        if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            fail("another process has open", device);
        }

        termios tio{};
        if (::tcgetattr(fd_, &tio) != 0) {
            fail("not a serial port:", device);
        }

        ::cfmakeraw(&tio);
        tio.c_cflag |= CLOCAL | CREAD;
        tio.c_cflag &= ~(CRTSCTS | CSTOPB);

        // With VMIN 0 an empty read would return 0, which read() takes as a hang-up.
        tio.c_cc[VMIN] = 1;
        tio.c_cc[VTIME] = 0;

        if (::cfsetispeed(&tio, B115200) != 0 || ::cfsetospeed(&tio, B115200) != 0 ||
            ::tcsetattr(fd_, TCSANOW, &tio) != 0) {
            fail("cannot configure", device);
        }
    } catch (...) {
        ::close(fd_);
        throw;
    }

    // DTR stays raised: a CDC-ACM board can take it as "the host has the port open".

    // An FTDI adapter holds input for up to 16 ms; 1 ms in low-latency mode.
    serial_struct serial{};
    if (::ioctl(fd_, TIOCGSERIAL, &serial) == 0) {
        serial.flags |= ASYNC_LOW_LATENCY;
        ::ioctl(fd_, TIOCSSERIAL, &serial);
    }
    ::tcflush(fd_, TCIOFLUSH);
}

SerialPort::~SerialPort() {
    const auto deadline = std::chrono::steady_clock::now() + DRAIN_TIMEOUT;
    int queued = 0;
    while (::ioctl(fd_, TIOCOUTQ, &queued) == 0 && queued > 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    // Otherwise closing waits up to 30 s for a device that has stopped reading.
    ::tcflush(fd_, TCOFLUSH);
    ::close(fd_);
}

bool SerialPort::read(std::string& buffer) {
    char chunk[512];
    while (true) {
        const ssize_t n = ::read(fd_, chunk, sizeof(chunk));
        if (n > 0) {
            buffer.append(chunk, static_cast<size_t>(n));
            if (static_cast<size_t>(n) < sizeof(chunk)) {
                return true;
            }
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            // 0: hung up. An error such as EIO: gone.
            return n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK);
        }
    }
}

bool SerialPort::write(std::string_view data, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!data.empty()) {
        const ssize_t n = ::write(fd_, data.data(), data.size());
        if (n > 0) {
            data.remove_prefix(static_cast<size_t>(n));
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
            return false;
        }
        const auto left =
            std::chrono::ceil<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) {
            return false;
        }
        pollfd waiting{fd_, POLLOUT, 0};
        if (::poll(&waiting, 1, static_cast<int>(left)) < 0 && errno != EINTR) {
            return false;
        }
    }
    return true;
}

}
