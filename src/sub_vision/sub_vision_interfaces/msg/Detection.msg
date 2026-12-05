# One prop in one frame.

# results[0].hypothesis.class_id is the prop's name.
vision_msgs/Detection2D detection

# In image pixels, in the prop's keypoint order, each with a 0 to 1 score that it is in view.
vision_msgs/Point2D[] keypoints
float32[] keypoint_scores

# The prop's frame in the camera optical frame; the covariance holds position only.
geometry_msgs/PoseWithCovariance pose
bool pose_valid
