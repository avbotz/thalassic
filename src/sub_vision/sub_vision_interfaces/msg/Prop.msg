# A prop's pose in odom: seen and tracked, or placed there by the course map.

# odom; stamp of the newest measurement.
std_msgs/Header header

string name

# The track behind the name: another id under the same name means that it is now another object, not that this one moved. 0: from the
# course map.
uint32 id

# The prop's frame: x through it (the way to pass), y left, z up. Upright, so only yaw is estimated: roll and pitch
# are zero with zero variance.
geometry_msgs/PoseWithCovariance pose

# Measurements averaged into the pose. 0: never seen, known only from the course map.
uint32 times_seen

# What it shows, once read, e.g. the gate's left_panel: SURVEY.
diagnostic_msgs/KeyValue[] labels
