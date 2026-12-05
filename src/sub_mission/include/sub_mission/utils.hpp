#pragma once

#include <string>
#include <vector>

std::string missionsDirectory();
std::string treesDirectory();

// Accepts a mission name ("pool_a") or a file path.
std::string resolveMissionPath(const std::string &name_or_path);

// Sorted.
std::vector<std::string> availableMissions();

// Trees, then missions, each sorted. Registering all lets a mission run any of them as a SubTree.
std::vector<std::string> treeFiles();
