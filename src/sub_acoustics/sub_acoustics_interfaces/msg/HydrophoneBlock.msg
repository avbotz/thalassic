# Consecutive samples of every hydrophone, from the driver of whatever digitises them.

# Stamp of the first sample; frame_id of the array, whose elements' positions sub_acoustics has as a parameter.
std_msgs/Header header

float64 sample_rate  # [Hz] per channel
uint8 channels
int16[] data         # interleaved: channel 0's first sample, channel 1's first, ...

# Samples lost since the previous block (the driver could not keep up).
uint32 dropped
