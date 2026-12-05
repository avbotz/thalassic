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
#include <filesystem>
#include <format>
#include <fstream>
#include <stdexcept>
#include <system_error>
#include <thread>

using namespace std::chrono_literals;

namespace sub_serial_drivers {
namespace {

// The longest closing waits for what was last written to reach the device.
constexpr auto DRAIN_TIMEOUT = 50ms;

speed_t to_speed(int baud) {
    switch (baud) {
        case 9600:
            return B9600;
        case 19200:
            return B19200;
        case 38400:
            return B38400;
        case 57600:
            return B57600;
        case 115200:
            return B115200;
        case 230400:
            return B230400;
        case 460800:
            return B460800;
        case 921600:
            return B921600;
        default:
            throw std::invalid_argument(std::format("unsupported baud rate {}", baud));
    }
}

[[noreturn]] void fail(const char* what, const std::string& device) {
    throw std::system_error(errno, std::generic_category(), std::format("{} {}", what, device));
}

// The latency timer [ms] the USB adapter's driver reports in sysfs, if it has one (FTDI does).
std::optional<int> read_latency_timer(const std::string& device) {
    std::error_code error;
    const std::filesystem::path tty = std::filesystem::canonical(device, error).filename();
    if (error) {
        return std::nullopt;
    }
    std::ifstream file(std::filesystem::path("/sys/class/tty") / tty / "device" / "latency_timer");
    int milliseconds = 0;
    if (file >> milliseconds) {
        return milliseconds;
    }
    return std::nullopt;
}

}  // namespace

SerialPort::SerialPort(const std::string& device, int baud) {
    const speed_t speed = to_speed(baud);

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

        // Non-blocking, so these never make read() wait. With VMIN 1 an empty read fails with EAGAIN; with VMIN 0 it
        // would return 0, which read() takes as a hang-up.
        tio.c_cc[VMIN] = 1;
        tio.c_cc[VTIME] = 0;

        if (::cfsetispeed(&tio, speed) != 0 || ::cfsetospeed(&tio, speed) != 0 ||
            ::tcsetattr(fd_, TCSANOW, &tio) != 0) {
            fail("cannot configure", device);
        }
    } catch (...) {
        ::close(fd_);
        throw;
    }

    // DTR and RTS stay raised, as opening left them: a CDC-ACM board can take DTR as "the host has the port open".

    // An FTDI adapter holds input for up to 16 ms (its latency timer) before passing it on; 1 ms in low-latency mode.
    serial_struct serial{};
    if (::ioctl(fd_, TIOCGSERIAL, &serial) == 0) {
        serial.flags |= ASYNC_LOW_LATENCY;
        ::ioctl(fd_, TIOCSSERIAL, &serial);
    }
    latency_timer_ = read_latency_timer(device);
    // Nothing from before this open counts.
    ::tcflush(fd_, TCIOFLUSH);
}

SerialPort::~SerialPort() {
    // Let the last write (sub_low's stop on exit) reach the device: discarding output cancels even what is in flight.
    const auto deadline = std::chrono::steady_clock::now() + DRAIN_TIMEOUT;
    int queued = 0;
    while (::ioctl(fd_, TIOCOUTQ, &queued) == 0 && queued > 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    // Then discard the rest: otherwise closing waits up to 30 s for a device that has stopped reading.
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
            // Nothing more for now, or 0 (hung up) or an error such as EIO (gone).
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
        // Wait for room, up to the deadline.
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

}  // namespace sub_serial_drivers
