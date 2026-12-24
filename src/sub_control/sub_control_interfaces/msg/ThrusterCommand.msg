# Normalized command per thruster each control cycle (zeros while killed, let go or in failsafe). Index i
# is thruster_<i>_link and ESC channel i; positive pushes along +X for a right-hand propeller.
# sub_control keeps the eight within its current_limit; the firmware scales them all down together if
# they would draw more than its own. sub_low and the simulator clamp to +-1 and drop commands older than
# their watchdog, so header.stamp must be when it was computed.
std_msgs/Header header
float64[8] command
