# Commanded target minus measured state each control cycle, except while awaiting the EKF pose
# reset after a kill-switch release. Zero on arrival, not on catching the reference. Axes [x, y, z].
#   pos_error - odom ENU [m]; z is altitude when holding altitude. Zero on non-POSITION axes.
#   att_error - body FLU rotation vector [rad], current to target. Zero on non-POSITION axes.
std_msgs/Header header
float64[3] pos_error
float64[3] att_error

# How the errors are to be read: zero is arrival only on an axis in POSITION that is measured.
uint8[6] mode      # MotionSetpoint mode of each axis; POSITION, right where it is, while let go (ControllerStatus)
bool altitude      # z is tracking DVL altitude
bool xy_measured   # the DVL is fused; otherwise x and y are dead reckoned from what the thrusters were asked for
bool z_measured    # z is known: by the pressure sensor or, for minutes without it, the DVL's vertical velocity

# Id of the last MotionSetpoint taken up or rejected (0 if none). Unless it was rejected, the errors
# above reflect that command. Back to 0 when its targets were dropped: a pose reset during a run
# (control/pose_reset) holds where the vehicle is, and so does a sub_control that crashed and came back, but not a
# vehicle that was let go. Send it again.
uint64 command_id
# Of the last one rejected, which a later command does not overwrite. sub_control logs why, unless it is killed or not
# armed: then it rejects all but a let-go.
uint64 rejected_id
