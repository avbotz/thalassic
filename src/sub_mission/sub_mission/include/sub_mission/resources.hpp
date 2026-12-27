#pragma once

#include <string>
#include <vector>

namespace sub_mission {

// Accepts a mission name ("gate") or a file path.
std::string resolveMissionPath(const std::string &name_or_path);

// Sorted.
std::vector<std::string> availableMissions();

// Groot2's, which includes every tree and mission.
std::string projectFile();

}  // namespace sub_mission
