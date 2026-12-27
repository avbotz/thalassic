#include "sub_mission/resources.hpp"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <system_error>

#include "ament_index_cpp/get_package_share_directory.hpp"

namespace sub_mission {

namespace {

std::string resourcesDirectory() {
    try {
        return ament_index_cpp::get_package_share_directory("sub_mission") + "/resources";
    } catch (const std::exception &) {
        return "resources";
    }
}

std::string missionsDirectory() { return resourcesDirectory() + "/missions"; }

}  // namespace

std::string projectFile() { return resourcesDirectory() + "/Project.btproj"; }

std::string resolveMissionPath(const std::string &name_or_path) {
    if (name_or_path.find('/') != std::string::npos || std::filesystem::exists(name_or_path)) {
        // BehaviorTree.CPP cannot load a bare file name.
        return std::filesystem::absolute(name_or_path).string();
    }
    std::string file_name = name_or_path;
    const std::string extension = ".xml";
    if (file_name.size() < extension.size() ||
        file_name.compare(file_name.size() - extension.size(), extension.size(), extension) != 0) {
        file_name += extension;
    }
    return missionsDirectory() + "/" + file_name;
}

std::vector<std::string> availableMissions() {
    std::vector<std::string> names;
    std::error_code error;
    for (const auto &entry : std::filesystem::directory_iterator(missionsDirectory(), error)) {
        // Not the dead links that --symlink-install leaves to deleted files.
        if (entry.path().extension() == ".xml" && std::filesystem::exists(entry.path(), error)) {
            names.push_back(entry.path().stem().string());
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

}  // namespace sub_mission
