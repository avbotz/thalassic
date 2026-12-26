# Motion command with a mode per axis (e.g. surge at a set speed while holding depth and heading).
# Axes are [x, y, z, roll, pitch, yaw]; a KEEP axis carries on as it was.
# See https://sw.avbotz.com/thalassic/control/#command-interface.
#
# Positions are in odom (ENU, z up): x, y and yaw are zeroed at the last kill-switch release or
# reset_pose call; z is pressure depth, so 1 m deep is z = -1. Rotations are ZYX Euler angles [rad]
# of the body in odom; rotational velocities are their rates [rad/s].

std_msgs/Header header

uint8 KEEP=0      # leave this axis as it is
uint8 POSITION=1  # move smoothly to `position` and hold it
uint8 VELOCITY=2  # track `velocity`
uint8 HOLD=3      # come to a smooth stop and hold wherever that is
uint8 EFFORT=4    # open loop: push with `effort` along the body axis, no feedback
uint8[6] mode

# An EFFORT of 0 on all six axes lets go of the vehicle: no thrust, as after a release, until a command asks for motion.
# A HOLD, levelling or a velocity of 0 does not, and neither a timeout, a pose reset nor a crash starts a propeller.

float64[6] position  # POSITION target [m, m, m, rad, rad, rad]
float64[6] velocity  # VELOCITY target [m/s, m/s, m/s, rad/s, rad/s, rad/s]
float64[6] effort    # EFFORT [N, N, N, N*m, N*m, N*m] along/about body x, y, z

# x and y share a mode. HEADING: velocity along the yaw-only heading (pitch does not make
# "forward" a dive); WORLD: along odom x/y.
uint8 HEADING=0
uint8 WORLD=1
uint8 velocity_frame

# z tracks DVL altitude above the bottom (positive up) instead of odom z. z POSITION only; >= 0.
bool altitude

# z may go above safety.min_depth, to surface in the octagon; without it a target up there stops at that depth, since a
# breach anywhere else ends the run. Lasts until the next command that names z.
bool surfacing

# [s] VELOCITY and EFFORT axes HOLD unless resent within this long of header.stamp (or arrival, if
# earlier or unstamped), so a stopped stream cannot drive the vehicle away. 0 latches them.
float64 timeout

# Fraction of the trajectory's velocity limits to move the axes of this command at, in (0, 1], until
# another command sets them; 0 is 1. Slows an approach without changing the limits.
float64 speed

# Echoed as command_id in control/error and control/status once this command was taken up or rejected.
# Which of the two, rejected_id in the one and command_rejected in the other tell. 0: no id.
uint64 id
