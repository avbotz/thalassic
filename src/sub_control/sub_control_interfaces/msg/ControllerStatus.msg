# https://sw.avbotz.com/thalassic/control/#outputs. Axes are [x, y, z, roll, pitch, yaw]: translation in odom (ENU) and
# ZYX Euler angles, unless a field says body (FLU).
std_msgs/Header header

uint8[6] mode  # of MotionSetpoint
bool altitude  # z is tracking DVL altitude
float64[6] target
float64[6] reference_position
float64[6] reference_velocity
float64[6] reference_acceleration

float64[6] wrench_command   # body [N, N*m]
float64[6] wrench_achieved  # body [N, N*m]
float64[6] integral         # body [m/s^2, rad/s^2]

float64[8] thruster_force    # [N] along each thruster's mounted +X
float64[8] thruster_command  # -1 to 1
bool[8] thruster_saturated
float64[8] thruster_health   # 1 healthy, 0 failed
float64 thruster_current     # [A] of all together, at 20 V
bool current_limited
bool[6] axis_controllable    # by the thrusters that still work

bool killed
bool armed
bool failsafe     # no state estimate or no IMU: thrusters off, the vehicle floats up
bool imu_ok
bool dvl_ok       # x and y are measured
bool depth_ok     # z is measured
bool altitude_ok
bool let_go       # no thrust until a command asks for motion: since the release, or an EFFORT of 0 on all six axes
float64 state_age  # [s]

uint64 command_id      # as in control/error
bool command_rejected

uint32 pose_resets  # count of the last control/pose_reset: whoever knows of fewer has one coming
