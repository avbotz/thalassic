# What the mission is doing: latched, at every change and at 1 Hz. And from sub_mission_restart, which waits for the next
# release also while a mission runs, what that will run: latched, at every change.
std_msgs/Header header

uint8 WAITING=0      # for the kill-switch release and sub_control to arm
uint8 RUNNING=1
uint8 SUCCEEDED=2
uint8 FAILED=3
uint8 STOPPED=4      # killed or interrupted
uint8 state

string mission
string role
float32 start_heading  # [rad] the gate's bearing from the heading at the release; nan if unknown
string task          # the Task running now, or empty
float32 elapsed      # [s] since the run started
float32 time_left    # [s] of the run
TaskStatus[] tasks   # in the order they were first met
string[] warnings    # what is wrong now, e.g. no vision/props; empty if nothing
