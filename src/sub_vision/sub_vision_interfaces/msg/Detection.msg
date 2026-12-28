# One prop in one frame. results[0].hypothesis.class_id is its name.
vision_msgs/Detection2D detection

# [px], in the prop's keypoint order; the scores, 0 to 1, are that it is in view.
vision_msgs/Point2D[] keypoints
float32[] keypoint_scores

# Of the prop's frame in the camera optical frame; the covariance holds position only.
geometry_msgs/PoseWithCovariance pose
bool pose_valid
