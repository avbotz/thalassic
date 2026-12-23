#include "sub_mission/resources.hpp"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <system_error>

#include "ament_index_cpp/get_package_share_directory.hpp"

namespace {

std::string resourcesDirectory() {
    try {
        return ament_index_cpp::get_package_share_directory("sub_mission") + "/resources";
    } catch (const std::exception &) {
        return "resources";
    }
}

std::vector<std::string> listXmlFiles(const std::string &directory, const bool stem_only) {
    std::vector<std::string> files;
    std::error_code error;
    for (const auto &entry : std::filesystem::directory_iterator(directory, error)) {
        // Skip dangling symlinks: --symlink-install leaves dead links in install/ to deleted trees.
        if (entry.path().extension() == ".xml" && std::filesystem::exists(entry.path(), error)) {
            files.push_back(stem_only ? entry.path().stem().string() : entry.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

}  // namespace

std::string missionsDirectory() { return resourcesDirectory() + "/missions"; }

std::string treesDirectory() { return resourcesDirectory() + "/trees"; }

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

std::vector<std::string> availableMissions() { return listXmlFiles(missionsDirectory(), true); }

std::vector<std::string> treeFiles() {
    std::vector<std::string> files = listXmlFiles(treesDirectory(), false);
    const std::vector<std::string> missions = listXmlFiles(missionsDirectory(), false);
    files.insert(files.end(), missions.begin(), missions.end());
    return files;
}
