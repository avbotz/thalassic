#include "sub_mission/checkpoint.hpp"

#include <cmath>
#include <exception>
#include <fstream>
#include <type_traits>

#include <nlohmann/json.hpp>

// JSON has no nan: it is written as null.
template <>
struct nlohmann::adl_serializer<sub_mission::BlackboardEntries::mapped_type> {
    static void to_json(json& json, const sub_mission::BlackboardEntries::mapped_type& entry) {
        std::visit([&](const auto& value) { json = value; }, entry);
    }
    static void from_json(const json& json, sub_mission::BlackboardEntries::mapped_type& entry) {
        if (json.is_string()) {
            entry = json.get<std::string>();
        } else {
            entry = json.is_null() ? NAN : json.get<double>();
        }
    }
};

namespace sub_mission {

static void to_json(nlohmann::json& json, const MissionParameters& parameters) {
    MissionParameters::for_each(parameters, [&](const char* name, const auto& value) { json[name] = value; });
}

static void from_json(const nlohmann::json& json, MissionParameters& parameters) {
    MissionParameters::for_each(parameters, [&](const char* name, auto& value) {
        const nlohmann::json& given = json.at(name);
        if constexpr (std::is_same_v<std::remove_reference_t<decltype(value)>, double>) {
            value = given.is_null() ? NAN : given.get<double>();
        } else {
            given.get_to(value);
        }
    });
}

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Point, x, y)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(TaskRecord, name, state, duration, crashes)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(RunRecord, started, crashes, pose_resets, has_moved_vehicle, parameters, odom, tasks,
                                   spent, bumps, way, blackboard)

void Checkpoint::save(const std::filesystem::path& file) const {
    nlohmann::json json = {{"next", next}, {"release", release}, {"run", nullptr}};
    if (run) {
        json["run"] = *run;
    }
    const std::filesystem::path partial = file.string() + ".tmp";
    std::ofstream stream;
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.open(partial);
    stream << json;
    stream.close();
    std::filesystem::rename(partial, file);
}

std::optional<Checkpoint> Checkpoint::load(const std::filesystem::path& file) {
    try {
        std::ifstream stream(file);
        const auto json = nlohmann::json::parse(stream);
        Checkpoint checkpoint;
        json.at("next").get_to(checkpoint.next);
        json.at("release").get_to(checkpoint.release);
        if (!json.at("run").is_null()) {
            checkpoint.run = json.at("run").get<RunRecord>();
        }
        return checkpoint;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

}
