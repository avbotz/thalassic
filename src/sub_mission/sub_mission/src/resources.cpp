#include "sub_mission/resources.hpp"

#include <algorithm>
#include <filesystem>

#include "ament_index_cpp/get_package_share_directory.hpp"

namespace sub_mission {

namespace {

std::filesystem::path resources() {
    return std::filesystem::path(ament_index_cpp::get_package_share_directory("sub_mission")) / "resources";
}

}

std::string project_file() { return resources() / "Project.btproj"; }

std::string mission_path(const std::string& name_or_path) {
    if (name_or_path.find('/') != std::string::npos || std::filesystem::exists(name_or_path)) {
        return std::filesystem::absolute(name_or_path);
    }
    return (resources() / "missions" / name_or_path).replace_extension(".xml");
}

std::vector<std::string> available_missions() {
    std::vector<std::string> names;
    for (const auto& entry : std::filesystem::directory_iterator(resources() / "missions")) {
        if (entry.path().extension() == ".xml") {
            names.push_back(entry.path().stem());
        }
    }
    std::ranges::sort(names);
    return names;
}

}
