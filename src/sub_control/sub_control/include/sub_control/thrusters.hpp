#pragma once

#include "sub_control/allocator.hpp"
#include "sub_control/axes.hpp"
#include "sub_control/thruster_curve.hpp"

namespace sub_control {

struct ThrusterSettings {
    ThrusterCurve curve{16.0};
    double power_limit{1.0};
    double current_limit{60.0};  // [A]
    ThrusterArray health{1, 1, 1, 1, 1, 1, 1, 1};
    ThrusterFlags reversed{};
    Vector6d axis_weights{Vector6d::Ones()};
    double max_command_rate{0.0};
};

struct ThrusterOutput {
    ThrusterArray force{};  // [N]
    ThrusterArray command{};
    ThrusterFlags saturated{};
    Vector6d achieved{Vector6d::Zero()};
    double current{0.0};  // [A]
    bool current_limited{false};
};

ThrusterOutput drive_thrusters(const ThrusterAllocator& allocator, const Vector6d& wrench,
                               const ThrusterSettings& settings, const ThrusterArray& previous, double dt);

class Thrusters {
   public:
    void set_layout(const ThrusterGeometries& thrusters, const Eigen::Vector3d& center_of_gravity);
    void set_settings(const ThrusterSettings& settings);

    const ThrusterOutput& drive(const Vector6d& wrench, double dt);
    void stop();

    const ThrusterSettings& settings() const { return settings_; }
    const ThrusterOutput& output() const { return output_; }
    const Vector6d& wrench() const { return wrench_; }
    const AxisFlags& controllable() const { return controllable_; }
    bool moves_straight() const { return moves_straight_; }

   private:
    void work_around_failures();

    ThrusterAllocator allocator_;
    ThrusterSettings settings_;
    ThrusterSettings effective_;
    AxisFlags controllable_{true, true, true, true, true, true};
    bool moves_straight_{true};
    Vector6d wrench_{Vector6d::Zero()};
    ThrusterOutput output_;
};

}
