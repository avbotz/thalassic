# All detections from one camera frame for one task.

# header.stamp matches the source image; header.frame_id is the camera optical frame.
std_msgs/Header header

# Task / model that produced these detections (e.g. "gate").
string task

Detection[] detections
