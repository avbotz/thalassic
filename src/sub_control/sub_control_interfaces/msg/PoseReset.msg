# sub_control re-zeroed x, y and yaw of odom: what was kept in odom from before header.stamp is in the old frame. Latched.
std_msgs/Header header

uint32 count  # since sub_control started
bool new_run  # at a release: forget what was seen. Else during a run; after a crash of sub_control the origin is 0, 0, 0

# The new origin in the old frame.
float64 x
float64 y
float64 yaw
