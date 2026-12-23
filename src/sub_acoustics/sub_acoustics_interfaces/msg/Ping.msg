# One ping, heard by every hydrophone.

# When it arrived; frame_id of the array.
std_msgs/Header header

float64 frequency  # [Hz]
float64 snr        # [dB] of the band the ping is in

# Unit vector from the array towards the pinger, in the array's frame, and its covariance. In a shallow pool reflections spoil
# its elevation, not its azimuth.
geometry_msgs/Vector3 direction
float64[9] covariance

# 0 to 1: how well one plane wave explains the phases. Under 0.85 the direction is not to be used; whoever works out the
# direction itself has to fill this in.
float64 fit
float32[] phases   # [rad] of each channel against channel 0, uncorrected, so that a bag can be calibrated again; NaN: not heard
