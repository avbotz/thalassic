#ifndef SUB_CONTROL_UTILS_HPP_
#define SUB_CONTROL_UTILS_HPP_

#include <Eigen/Dense>
#include <Eigen/Geometry>

static constexpr int NUM_THRUSTERS = 8;
static constexpr int NUM_DOF = 6;

using Vector6d = Eigen::Matrix<double, NUM_DOF, 1>;

// Axis order of every 6-vector: forces [x, y, z] then torques [roll, pitch, yaw], or positions then ZYX Euler angles.
enum Axis { X = 0, Y = 1, Z = 2, ROLL = 3, PITCH = 4, YAW = 5 };

// Open-loop ESCs: thrust depends on battery voltage. data/t200_thrust.csv (T200 at 10-20 V, also read by the
// simulator) is interpolated at this voltage, clamped to that range.
inline constexpr double DEFAULT_THRUSTER_VOLTAGE = 16.0;
void set_thruster_voltage(double voltage);
double thruster_voltage();

// Inverse T200 curve, right-hand propeller: force [N] along +X -> command in [-1, 1] (+/-400 us). Same curve as the
// simulator. The deadband collapses to 0; NaN maps to 0, here and in norm_to_force().
double force_to_norm(double force_n);

// Forward T200 curve: normalized command -> force [N].
double norm_to_force(double normalized);

// Either hand. A left-hand propeller mirrors a right-hand one: thrust(cmd) = norm_to_force(-cmd), so the force along
// +X spans [norm_to_force(-1), norm_to_force(1)] either way.
double thruster_command(double force_n, bool reversed);
double thruster_force(double command, bool reversed);

// What a thruster draws at `command` [A], from the same T200 measurements, at the voltage set_current_voltage() gave.
// Nothing measures the battery and the same command draws more the higher it is, so count at the highest it gets.
inline constexpr double DEFAULT_CURRENT_VOLTAGE = 20.0;
void set_current_voltage(double voltage);
double thruster_current(double command, bool reversed);

// Angle wrapped into [-pi, pi].
double wrap_angle(double angle);

// Body-to-world rotation for ZYX Euler angles [roll, pitch, yaw]
// (R = Rz(yaw) * Ry(pitch) * Rx(roll)), and back.
Eigen::Quaterniond quaternion_from_rpy(const Eigen::Vector3d& rpy);
Eigen::Vector3d rpy_from_quaternion(const Eigen::Quaterniond& q);

// Body-frame rotation vector (axis * angle, short way) carrying `current` onto `target`. Unlike Euler differences it
// matches the body-rate feedback frame and has no singularity, so a large yaw move leaks no roll/pitch torque.
Eigen::Vector3d attitude_error(const Eigen::Quaterniond& target, const Eigen::Quaterniond& current);

// Body angular velocity [p, q, r] for ZYX Euler angles changing at `rates`.
Eigen::Vector3d euler_rates_to_body(const Eigen::Vector3d& rpy, const Eigen::Vector3d& rates);

#endif  // SUB_CONTROL_UTILS_HPP_
