# In odom, stamped with the newest measurement.
std_msgs/Header header

string name

# Another id under the same name is another object, not this one moved. 0: from the course map.
uint32 id

# x through the prop (the way to pass), y left, z up. Upright: roll and pitch are zero with zero variance.
geometry_msgs/PoseWithCovariance pose

# 0: known only from the course map.
uint32 times_seen

# What it shows, once read, e.g. the gate's left_panel: SURVEY.
diagnostic_msgs/KeyValue[] labels
