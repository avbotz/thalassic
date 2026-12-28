# Commanded target minus measured state: zero on arrival, and on every axis that is not in POSITION.
std_msgs/Header header
float64[3] pos_error  # [m] odom (ENU); z is altitude while that is tracked
float64[3] att_error  # [rad] rotation vector in the body (FLU), current to target

uint8[6] mode     # of MotionSetpoint; POSITION, right where it is, while let go
bool altitude     # z is tracking DVL altitude
bool xy_measured  # else dead reckoned from the thrust
bool z_measured   # by the pressure sensor or, for minutes without it, the DVL's vertical velocity

# The last MotionSetpoint taken up or rejected. 0: none, or its targets were dropped by a pose reset or a crash of
# sub_control, which holds where the vehicle is. Send it again.
uint64 command_id
# The last one rejected, which a later command does not overwrite.
uint64 rejected_id
