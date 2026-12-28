#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace sub_control {

using PublisherId = std::array<std::uint8_t, 16>;

struct RunState {
    std::uint32_t pose_resets{0};
    bool commanded{false};
    PublisherId ekf{};
    double x{0.0};
    double y{0.0};    // [m]
    double yaw{0.0};  // [rad]
    double heading_offset{0.0};
};

// A file that only a crash leaves behind: a kill or an orderly exit removes it.
class RunMarker {
   public:
    // In RAM, so that a reboot clears it.
    RunMarker(std::string space, std::size_t domain);

    bool refresh(const RunState& run) const;
    void clear() const;
    std::optional<RunState> find(double max_age) const;

   private:
    std::filesystem::path path_;
};

}
