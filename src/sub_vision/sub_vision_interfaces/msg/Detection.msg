# One object detection with 3D metadata.

# bbox in source-image pixels + class hypotheses (id/label/score).
vision_msgs/Detection2D detection

# Radians from the optical axis to the bbox center (atan(x/z), atan(y/z) of the undistorted ray);
# a post-processor may aim them at a better-known point instead. Optical frame: positive
# horizontal = right of center, positive vertical = below center. sub_mission steers these to ~0.
# Always filled; 0 when the camera is uncalibrated (K is zero).
float32 bearing_horizontal
float32 bearing_vertical

# Meters from the camera optical frame to the object; NaN unless a post-processor fills it in.
float32 distance_m

# Object pose in the camera optical frame; meaningful only when pose_valid is true.
geometry_msgs/Pose pose
bool pose_valid

# Task-specific metadata (e.g. "yaw_deg").
diagnostic_msgs/KeyValue[] extra
