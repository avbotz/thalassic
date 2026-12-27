#include "game.hpp"

#include <map>
#include <sstream>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace {

YAML::Node find(const std::string &path) {
    static const YAML::Node game = YAML::LoadFile(GAME_FILE);
    YAML::Node found = game;
    std::istringstream keys(path);
    for (std::string key; std::getline(keys, key, '.');) {
        const YAML::Node here = found, next = here.IsSequence() ? here[std::stoul(key)] : here[key];
        if (!next.IsDefined()) {
            throw std::runtime_error(std::string(GAME_FILE) + " has no " + path);
        }
        found.reset(next);
    }
    return found;
}

}  // namespace

double game_number(const std::string &path) {
    static std::map<std::string, double> known;  // the referee asks in every tick
    const auto number = known.find(path);
    return number != known.end() ? number->second : known[path] = find(path).as<double>();
}

std::string game_word(const std::string &path) { return find(path).as<std::string>(); }
