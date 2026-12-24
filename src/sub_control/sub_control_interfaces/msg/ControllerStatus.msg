# sub_control's state each control cycle, except while awaiting the EKF pose reset after a
# kill-switch release (https://sw.avbotz.com/thalassic/control/#outputs). Axes are [x, y, z,
# roll, pitch, yaw]: odom ENU translation and ZYX Euler angles unless a field says body (FLU).
std_msgs/Header header

uint8[6] mode    # MotionSetpoint mode of each axis
bool altitude    # z is tracking DVL altitude
float64[6] target  # where POSITION axes are headed; the reference position on the others

# Smoothed trajectory toward the target.
float64[6] reference_position
float64[6] reference_velocity
float64[6] reference_acceleration

float64[6] wrench_command   # body FLU [N, N*m] the control law asked for
float64[6] wrench_achieved  # what the thrusters can actually produce of it
float64[6] integral         # integral action, body [m/s^2, rad/s^2]
float64[6] disturbance      # disturbance observer estimate, body [N, N*m]

float64[8] thruster_force    # [N] along each thruster's mounted +X
float64[8] thruster_command  # normalized command sent to each thruster
bool[8] thruster_saturated   # at its force limit, or held back by the command slew limit
float64[8] thruster_health   # 1 healthy, 0 failed
float64 thruster_current     # [A] the commands draw together, counted at max_thruster_voltage
bool current_limited         # thrust is being given up to stay within current_limit
bool[6] axis_controllable    # false where the working thrusters cannot move this axis independently

bool killed
bool armed         # released after a kill and passed the pre-arm checks (control/armed)
bool failsafe      # no state estimate or no IMU: thrusters off, the vehicle floats up
bool imu_ok        # attitude is measured (IMU within safety.imu.thrusters_off_after)
bool dvl_ok        # x/y feedback active (the state estimate's x/y velocity variance is small)
bool depth_ok      # z feedback active (the state estimate's z variance is small)
bool altitude_ok   # DVL altitude available
bool let_go        # no thrust until a command asks for motion: since the release, or since an EFFORT of 0 on all
                   # six axes. Nothing is held then, and `mode` says EFFORT
float64 state_age  # [s] since the last odometry, by its stamp

# As in control/error.
uint64 command_id
bool command_rejected

uint32 pose_resets  # count of the last control/pose_reset: whoever knows of fewer has one coming
