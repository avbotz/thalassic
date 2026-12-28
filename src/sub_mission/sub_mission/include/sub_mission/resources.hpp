#pragma once

#include <string>
#include <vector>

namespace sub_mission {

std::string mission_path(const std::string& name_or_path);

std::vector<std::string> available_missions();

std::string project_file();

}
