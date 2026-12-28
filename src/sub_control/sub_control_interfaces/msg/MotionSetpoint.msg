# A mode per axis, [x, y, z, roll, pitch, yaw]. https://sw.avbotz.com/thalassic/control/#command-interface
#
# Positions are in odom (ENU): x, y and yaw are zeroed at the last release or reset_pose call; 1 m deep is z = -1.
# Rotations are ZYX Euler angles of the body in odom, rotational velocities their rates.

std_msgs/Header header

uint8 KEEP=0      # carry on as it was
uint8 POSITION=1  # move smoothly to `position` and hold it
uint8 VELOCITY=2  # track `velocity`
uint8 HOLD=3      # come to a smooth stop and hold wherever that is
uint8 EFFORT=4    # push with `effort` along the body axis, no feedback; 0 on all six axes lets go of the vehicle
uint8[6] mode

float64[6] position  # [m, m, m, rad, rad, rad]
float64[6] velocity  # [m/s, m/s, m/s, rad/s, rad/s, rad/s]
float64[6] effort    # body [N, N, N, N*m, N*m, N*m]

uint8 HEADING=0  # x and y along the heading, however the vehicle is pitched
uint8 WORLD=1    # x and y along odom's
uint8 velocity_frame

# z is the altitude above the bottom by the DVL. In POSITION only.
bool altitude

# z may go above safety.min_depth, to surface in the octagon: a breach anywhere else ends the run. Lasts until the next
# command that names z.
bool surfacing

# [s] VELOCITY and EFFORT axes HOLD unless resent within this long of header.stamp, or of the arrival if that is earlier
# or there is no stamp. 0: never.
float64 timeout

# Share of the velocity limits, in (0, 1], until another command sets it. 0 is 1.
float64 speed

# Echoed in control/error and control/status. 0: none.
uint64 id
