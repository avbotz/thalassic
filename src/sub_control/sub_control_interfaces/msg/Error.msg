# Commanded target minus measured state each control cycle, except while awaiting the EKF pose
# reset after a kill-switch release. Zero on arrival, not on catching the reference. Axes [x, y, z].
#   pos_error    - odom ENU [m]; z is altitude when holding altitude. Zero on non-POSITION axes.
#   vel_error    - body FLU [m/s]: VELOCITY target, else reference velocity, minus measured
#   att_error    - body FLU rotation vector [rad], current to target. Zero on non-POSITION axes.
#   angvel_error - body FLU [rad/s], as vel_error
std_msgs/Header header
float64[3] pos_error
float64[3] vel_error
float64[3] att_error
float64[3] angvel_error

# How the errors are to be read: zero is arrival only on an axis in POSITION that is measured.
uint8[6] mode      # MotionSetpoint mode of each axis; POSITION, right where it is, while let go (ControllerStatus)
bool altitude      # z is tracking DVL altitude
bool xy_measured   # the DVL is fused; otherwise x and y are dead reckoned from what the thrusters were asked for
bool z_measured    # z is known: by the pressure sensor or, for minutes without it, the DVL's vertical velocity

# Id of the last MotionSetpoint taken up (0 if none) and whether it was rejected (sub_control logs
# why). The errors above reflect that command. Back to 0 when its targets were dropped: a pose reset during a run
# (control/pose_reset) holds where the vehicle is, and so does a sub_control that crashed and came back, but not a
# vehicle that was let go. Send it again.
uint64 command_id
bool command_rejected
uint64 rejected_id  # of the last one rejected, which a later command does not overwrite
