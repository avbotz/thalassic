#include "sub_mission/checkpoint.hpp"

#include <cstdio>
#include <exception>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

void Checkpoint::save(const std::string &path) const {
    nlohmann::json json = {{"run", run},   {"started", started},     {"over", over},  {"resets", resets},
                           {"odom", odom}, {"arguments", arguments}, {"spent", spent}};
    json["tasks"] = nlohmann::json::array();
    for (const TaskRecord &task : tasks) {
        json["tasks"].push_back(
            {{"name", task.name}, {"state", task.state}, {"duration", task.duration}, {"crashes", task.crashes}});
    }
    json["blackboard"] = nlohmann::json::object();
    for (const auto &[key, value] : blackboard) {
        std::visit([&](const auto &held) { json["blackboard"][key] = held; }, value);
    }

    const std::string partial = path + ".tmp";
    std::ofstream file(partial, std::ios::trunc);
    file << json.dump(2) << '\n';
    file.close();
    if (!file || std::rename(partial.c_str(), path.c_str()) != 0) {
        throw std::runtime_error("cannot write " + path);
    }
}

std::optional<Checkpoint> Checkpoint::load(const std::string &path) {
    std::ifstream file(path);
    if (!file) {
        return std::nullopt;
    }
    try {
        const auto json = nlohmann::json::parse(file);
        Checkpoint checkpoint;
        json.at("run").get_to(checkpoint.run);
        json.at("started").get_to(checkpoint.started);
        json.at("over").get_to(checkpoint.over);
        json.at("resets").get_to(checkpoint.resets);
        json.at("odom").get_to(checkpoint.odom);
        json.at("arguments").get_to(checkpoint.arguments);
        json.at("spent").get_to(checkpoint.spent);
        for (const auto &task : json.at("tasks")) {
            checkpoint.tasks.push_back({task.at("name").get<std::string>(), task.at("state").get<std::uint8_t>(),
                                        task.at("duration").get<double>(), task.at("crashes").get<int>()});
        }
        for (const auto &[key, value] : json.at("blackboard").items()) {
            // NaN, which JSON has no word for, comes back as null: as good as unset.
            if (value.is_number()) {
                checkpoint.blackboard[key] = value.get<double>();
            } else if (value.is_string()) {
                checkpoint.blackboard[key] = value.get<std::string>();
            }
        }
        return checkpoint;
    } catch (const std::exception &) {
        return std::nullopt;
    }
}
