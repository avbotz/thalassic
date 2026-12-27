// The packaged trees and missions, as files: what BehaviorTree.CPP and Groot2 let pass without a word.

#include "fixture.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>

namespace {

const std::filesystem::path RESOURCES = SUB_MISSION_RESOURCES;

std::string text_of(const std::filesystem::path &path) {
    std::stringstream text;
    text << std::ifstream(path).rdbuf();
    return text.str();
}

// By their names in the project: trees/gate.xml.
std::map<std::string, std::string> packaged_files() {
    std::map<std::string, std::string> files;
    for (const char *directory : {"trees", "missions"}) {
        for (const auto &entry : std::filesystem::directory_iterator(RESOURCES / directory)) {
            if (entry.path().extension() == ".xml") {
                files[std::string(directory) + "/" + entry.path().filename().string()] = text_of(entry.path());
            }
        }
    }
    return files;
}

// The groups of every match.
std::vector<std::vector<std::string>> find_all(const std::string &text, const char *pattern) {
    const std::regex regex(pattern);
    std::vector<std::vector<std::string>> found;
    for (auto match = std::sregex_iterator(text.begin(), text.end(), regex); match != std::sregex_iterator(); ++match) {
        found.emplace_back(match->begin(), match->end());
    }
    return found;
}

// Of the nodes in a TreeNodesModel, each with the line that opens its node.
std::set<std::string> ports_of(const std::string &xml) {
    std::set<std::string> ports;
    std::string node;
    std::istringstream lines(xml.substr(xml.find("<TreeNodesModel>")));
    for (std::string line; std::getline(lines, line);) {
        node = line.find(" ID=") != std::string::npos ? line : node;
        if (line.find("put_port") != std::string::npos && node.find("<SubTree") == std::string::npos) {
            ports.insert(node + "\n" + std::regex_replace(line, std::regex(R"re( type="[^"]*")re"), ""));
        }
    }
    return ports;
}

}  // namespace

TEST_F(MissionTest, EveryPackagedMissionLoads) {
    for (const auto &[file, xml] : packaged_files()) {
        if (!file.starts_with("missions/")) {
            continue;
        }
        Scenario scenario;
        scenario.mission = std::filesystem::path(file).stem();
        start(scenario);
        pass(1.1);  // it says how it is once a second
        EXPECT_FALSE(ended()) << scenario.mission;
        EXPECT_TRUE(warns("the kill switch release"));
    }
}

TEST(Trees, HaveNamesOfTheirOwn) {
    // All are in one factory, where a second one of a name silently replaces the first.
    std::map<std::string, std::string> trees;
    for (const auto &[file, xml] : packaged_files()) {
        for (const auto &tree : find_all(xml, R"re(<BehaviorTree ID="(\w+)")re")) {
            const auto [first, is_first] = trees.emplace(tree[1], file);
            EXPECT_TRUE(is_first) << tree[1] << " is defined in " << first->second << " and " << file;
        }
    }
    EXPECT_GT(trees.size(), 0u);
}

TEST(Trees, WaitByTheMissionsClock) {
    // These run on the steady clock, in simulation too, and Timeout halts its child from another thread.
    for (const auto &[file, xml] : packaged_files()) {
        EXPECT_TRUE(find_all(xml, R"(<(Sleep|Delay|Timeout)\b)").empty()) << file << " should use Wait or Task";
    }
}

TEST(Trees, AreInGrootsProjectWithAllTheirPorts) {
    // Groot2 edits against its models, and the trees have the defaults of their ports from there. BehaviorTree.CPP lets
    // a port pass that it does not know.
    const std::string project = text_of(RESOURCES / "Project.btproj");
    const auto model = [&](const std::string &id) {
        const std::size_t begin = project.find("<SubTree ID=\"" + id + "\"");
        return begin == std::string::npos ? "" : project.substr(begin, project.find(" ID=", begin + 12) - begin);
    };
    for (const auto &[file, xml] : packaged_files()) {
        EXPECT_NE(project.find("<include path=\"" + file + "\"/>"), std::string::npos) << file << " is not in it";
        for (const auto &tree : find_all(xml, R"re(<BehaviorTree ID="(\w+)")re")) {
            EXPECT_TRUE(file.starts_with("missions/") || !model(tree[1]).empty()) << tree[1] << " is not modelled";
        }
        for (const auto &use : find_all(xml, R"re(<SubTree ID="(\w+)"([^>]*)>)re")) {
            for (const auto &port : find_all(use[2], R"re(\s([a-z]\w*)=)re")) {
                EXPECT_NE(model(use[1]).find("name=\"" + port[1] + "\""), std::string::npos)
                    << file << ": " << use[1] << " has no port " << port[1];
            }
        }
    }
    EXPECT_EQ(ports_of(project), ports_of(MissionTest::node_models()));
}

TEST(Trees, HaveTheSeasonsMeasuresByName) {
    // Those that no other number is likely to be: a 0.4 may be anything, and so may what is next to 0.
    std::map<std::string, double> telling;
    for (const auto &[name, size] : MissionTest::sizes()) {
        if (std::fabs(size) > 0.05 && std::format("{:g}", std::fabs(size)).size() > 4) {
            telling[name] = std::fabs(size);
        }
    }
    EXPECT_TRUE(telling.contains("octagon_radius") && telling.contains("slalom_half_gap"));
    for (auto [file, xml] : packaged_files()) {
        for (std::size_t begin = 0; (begin = xml.find("<!--", begin)) != std::string::npos;) {
            const std::size_t end = xml.find("-->", begin);
            std::replace_if(xml.begin() + begin, xml.begin() + end + 3, [](const char c) { return c != '\n'; }, ' ');
        }
        std::istringstream lines(xml);
        int number = 0;
        for (std::string line; std::getline(lines, line);) {
            ++number;
            for (const auto &literal : find_all(line, R"((?:^|[^\w.])(\d\.\d{2,}))")) {
                for (const auto &[name, size] : telling) {
                    EXPECT_GT(std::fabs(std::stod(literal[1]) - size), 0.003)
                        << file << ":" << number << ": " << literal[1] << " is @" << name;
                }
            }
        }
    }
}
