# One Task of the mission's tree.
uint8 PENDING=0
uint8 RUNNING=1
uint8 SUCCEEDED=2
uint8 FAILED=3
uint8 TIMED_OUT=4  # went over its budget
uint8 SKIPPED=5    # already done before a restart, or its condition did not hold

string name
uint8 state
float32 duration  # [s], so far if running
