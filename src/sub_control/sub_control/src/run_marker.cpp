#include "sub_control/run_marker.hpp"

#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <format>
#include <fstream>
#include <system_error>
#include <type_traits>

namespace sub_control {

namespace {

struct Mark {
    double uptime{0.0};  // [s]
    RunState run;
};
static_assert(std::is_trivially_copyable_v<Mark>);

// [s] since boot, which every process shares and nobody sets.
double uptime() {
    timespec t{};
    clock_gettime(CLOCK_BOOTTIME, &t);
    return static_cast<double>(t.tv_sec) + 1e-9 * static_cast<double>(t.tv_nsec);
}

}

RunMarker::RunMarker(std::string space, std::size_t domain) {
    std::ranges::replace(space, '/', '.');
    path_ = std::format("/dev/shm/sub_control{}.{}.{}", space, getuid(), domain);
}

bool RunMarker::refresh(const RunState& run) const {
    const std::filesystem::path next = path_.string() + ".new";
    const Mark mark{uptime(), run};
    if (!std::ofstream(next, std::ios::binary).write(reinterpret_cast<const char*>(&mark), sizeof mark).flush()) {
        return false;
    }
    std::error_code error;
    std::filesystem::rename(next, path_, error);
    return !error;
}

void RunMarker::clear() const {
    std::error_code error;
    std::filesystem::remove(path_, error);
}

std::optional<RunState> RunMarker::find(double max_age) const {
    Mark mark;
    if (!std::ifstream(path_, std::ios::binary).read(reinterpret_cast<char*>(&mark), sizeof mark)) {
        return std::nullopt;
    }
    const double age = uptime() - mark.uptime;
    return age >= 0.0 && age < max_age ? std::optional(mark.run) : std::nullopt;
}

}
