# A prop's tracked pose.

# odom; stamp of the newest measurement.
std_msgs/Header header

string name

# The prop's frame: x through it (the way to pass), y left, z up. Upright, so only yaw is estimated: roll and pitch
# are zero with zero variance.
geometry_msgs/PoseWithCovariance pose

uint32 times_seen

# What it shows, once read, e.g. the gate's left_panel: SURVEY.
diagnostic_msgs/KeyValue[] labels
