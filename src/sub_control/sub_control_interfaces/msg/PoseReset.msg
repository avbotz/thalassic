# sub_control re-zeroed x, y and yaw of odom. Latched (control/pose_reset): whatever was kept in odom from
# before header.stamp is in the old frame. Depth, roll and pitch do not change.
std_msgs/Header header

uint32 count   # since sub_control started
bool new_run   # at a kill-switch release: forget what was seen. False: during a run, because reset_pose was called, the
               # state estimate restarted or jumped, or sub_control crashed and came back (at 0, 0, 0: nothing moved, but
               # the targets are gone)

# The new origin in the old frame, to carry over what is kept.
float64 x
float64 y
float64 yaw
