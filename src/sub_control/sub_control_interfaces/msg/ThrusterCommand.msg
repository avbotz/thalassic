# Normalized command per thruster each control cycle (zeros while killed or in failsafe). Index i
# is thruster_<i>_link and ESC channel i; positive pushes along +X for a right-hand propeller.
# sub_low, the firmware and the simulator clamp to +-0.6 (MAX_POWER_LIMIT) and drop commands older
# than their watchdog, so header.stamp must be when it was computed.
std_msgs/Header header
float64[8] command
