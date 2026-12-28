uint8 PENDING=0
uint8 RUNNING=1
uint8 SUCCEEDED=2
uint8 FAILED=3
uint8 TIMED_OUT=4
uint8 SKIPPED=5  # too little of the run was left for it

string name
uint8 state
float32 duration  # [s]
