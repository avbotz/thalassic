#pragma once

#include <functional>
#include <map>
#include <mutex>
#include <string>
#include "sub_mission/mission_clock.hpp"

#include "rclcpp/rclcpp.hpp"
#include "sub_vision_interfaces/msg/detection.hpp"
#include "sub_vision_interfaces/msg/detection_array.hpp"
#include "sub_vision_interfaces/srv/load_model.hpp"

// Latest detections and a load_model client per camera ("front", "down"). A camera without a running vision node is
// harmless: no detections arrive and load_model reports the service unavailable.
class VisionClient {
   public:
    struct Snapshot {
        sub_vision_interfaces::msg::DetectionArray::ConstSharedPtr detections;
        MissionClock::time_point received_at{};
    };

    explicit VisionClient(rclcpp::Node &node);

    // True for "front" and "down".
    bool hasCamera(const std::string &camera) const;

    // .detections is null until the first message; empty snapshot for an unknown camera.
    Snapshot latest(const std::string &camera) const;

    // Null for unknown cameras.
    rclcpp::Client<sub_vision_interfaces::srv::LoadModel>::SharedPtr loadModelClient(const std::string &camera) const;

    // Highest-scoring detection with array.task == task and class_id == class_id (each if non-empty), score >=
    // min_score and accept(detection) (if given); null if none.
    static const sub_vision_interfaces::msg::Detection *bestMatch(
        const sub_vision_interfaces::msg::DetectionArray &array, const std::string &task, const std::string &class_id,
        double min_score, const std::function<bool(const sub_vision_interfaces::msg::Detection &)> &accept = {});

   private:
    struct Source {
        rclcpp::Subscription<sub_vision_interfaces::msg::DetectionArray>::SharedPtr subscription;
        rclcpp::Client<sub_vision_interfaces::srv::LoadModel>::SharedPtr load_model_client;
        Snapshot snapshot;
    };

    // Guards each Source's snapshot, written from the executor thread; the rest is fixed after construction.
    mutable std::mutex mutex_;
    std::map<std::string, Source> sources_;
};
