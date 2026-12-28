# Latched, at every change and at 1 Hz. While WAITING it is about the next release's run.
std_msgs/Header header

uint8 WAITING=0
uint8 RUNNING=1
uint8 SUCCEEDED=2
uint8 FAILED=3
uint8 STOPPED=4  # killed or interrupted
uint8 state

string mission
string role
float32 start_heading  # [rad] the gate's bearing from the heading at the release; nan if unknown
string task            # empty between two
float32 elapsed        # [s]
float32 time_left      # [s]
TaskStatus[] tasks     # in the order they were first met
string[] warnings      # what is wrong now, or waited for, e.g. no vision/props
