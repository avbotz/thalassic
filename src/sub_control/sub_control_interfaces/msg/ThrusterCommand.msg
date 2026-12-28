# -1 to 1 for thruster_<i>_link, on ESC channel i; positive pushes along +X for a right-hand propeller. sub_low and the
# simulator drop commands older than their watchdog, so header.stamp must be when it was computed.
std_msgs/Header header
float64[8] command
