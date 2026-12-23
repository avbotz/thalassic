# Consecutive samples of every hydrophone, from the driver of whatever digitises them: 20 to 50 ms, all channels sampled at the
# same instant (1 us of skew between two is 14 degrees of phase at 40 kHz).

# Stamp of the first sample, on the ROS clock (a converter's own drifts); frame_id of the array, whose elements' positions
# sub_acoustics has as a parameter.
std_msgs/Header header

uint64 first_sample  # its number since the driver started: a jump is a gap, wherever it was lost
float64 sample_rate  # [Hz] per channel
uint8 channels
int16[] data         # interleaved: channel 0's first sample, channel 1's first, ...
