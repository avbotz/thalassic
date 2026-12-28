#include "sub_mission/props.hpp"

#include <algorithm>
#include <cmath>

#include "tf2/utils.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

namespace sub_mission {

Pose origin(const Prop& prop) {
    const auto& pose = prop.pose.pose;
    return {pose.position.x, pose.position.y, pose.position.z, 0.0, 0.0, tf2::getYaw(pose.orientation)};
}

double sigma(const Prop& prop) {
    const auto& c = prop.pose.covariance;  // x, y, z, roll, pitch, yaw, by rows
    return std::sqrt((c[0] + c[7]) / 2.0 + std::hypot((c[0] - c[7]) / 2.0, c[1]));
}

std::string label(const Prop& prop, const std::string& key) {
    const auto found = std::ranges::find_if(prop.labels, [&](const auto& entry) { return entry.key == key; });
    return found != prop.labels.end() ? found->value : "";
}

std::string left_panel(const Prop& gate) {
    const std::string left = label(gate, "left_panel"), right = label(gate, "right_panel");
    if (left == "SURVEY" || left == "SEARCH") {
        return left;
    }
    return right == "SURVEY" ? "SEARCH" : right == "SEARCH" ? "SURVEY" : "";
}

bool matches(const std::string& pattern, const std::string& name) {
    return pattern.ends_with('*') ? name.starts_with(pattern.substr(0, pattern.size() - 1)) : name == pattern;
}

void PropSet::update(const std::vector<Prop>& props, const Publisher& publisher) {
    if (publisher != publisher_) {
        for (const auto& [name, prop] : latest_) {
            // maybe_bin is what sub_vision was not sure of itself.
            if (prop.times_seen > 0 && !name.starts_with("maybe_")) {
                remembered_[name] = prop;
            }
        }
        publisher_ = publisher;
    }
    latest_.clear();
    for (const Prop& prop : props) {
        latest_[prop.name] = prop;
        if (prop.times_seen > 0) {
            remembered_.erase(prop.name);
        }
    }
    heard_ = MissionClock::unpaused();
}

void PropSet::clear() {
    latest_.clear();
    remembered_.clear();
}

const Prop* PropSet::find(const std::string& name, const unsigned min_seen) const {
    const auto now = latest_.find(name);
    const auto before = remembered_.find(name);
    const Prop* best = before != remembered_.end() ? &before->second : now != latest_.end() ? &now->second : nullptr;
    return best != nullptr && best->times_seen >= min_seen ? best : nullptr;
}

std::set<std::string> PropSet::names() const {
    std::set<std::string> names;
    for (const auto* props : {&latest_, &remembered_}) {
        for (const auto& [name, prop] : *props) {
            names.insert(name);
        }
    }
    return names;
}

}
