# One ping, heard by every hydrophone.

# When it arrived; frame_id of the array.
std_msgs/Header header

float64 frequency  # [Hz]
float64 snr        # [dB] of the band the ping is in

# Unit vector from the array towards the pinger, in the array's frame, and its covariance.
geometry_msgs/Vector3 direction
float64[9] covariance
