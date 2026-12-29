# Thalassic

High-level ROS 2 software stack for AVBotz's Marlin V3 AUV: it finds the props of a RoboSub course with two cameras, flies a whole run by itself, and does the same in a simulator that scores it by the handbook.

The documentation is located at https://sw.avbotz.com ([source](https://github.com/avbotz/software-docs)).

## Quick start

```bash
git clone --recurse-submodules https://github.com/avbotz/thalassic.git
cd thalassic
scripts/install.sh

pixi run up                 # simulation
pixi shell                  # interactive shell with ROS 2 + workspace
```

## A whole run

```bash
pixi run up -- mission:=competition course:=M1 coin_flip:=heads   # watch it
pixi run up -- headless:=true mission:=competition                # without a GPU or a window
pixi run up -- mission:=competition course:=random                # another layout every time; R7 is always the same one
pixi run up -- rendering_quality:=ultra                           # traces the light: for pictures, too slow to fly
ros2 run sub_sim score --courses D1,M1 --seeds 3                  # in a pixi shell: what to expect of a pool day, as a table
```

## On the vehicle

```bash
pixi run -e jetson start        # in the background: it outlives the tether
pixi run -e jetson preflight    # what to mend before it goes into the water, and what the next run is
pixi run -e jetson up           # on the bench: in this terminal, and without a mission unless one is given
```

What the next release of the kill switch runs, set between runs in `pixi shell -e jetson` or in a Parameters panel of Foxglove:

```bash
ros2 param set /marlin_v3/sub_mission mission competition
ros2 param set /marlin_v3/sub_mission role SEARCH           # or SURVEY
ros2 param set /marlin_v3/sub_mission start_heading 3.1416  # the gate's bearing [rad], positive to the left; 0.0 ahead, .nan not known
ros2 param set /marlin_v3/sub_mission run_time 900.0
ros2 param set /marlin_v3/sub_vision course_map maps/2027-08-01_10-00-00.yaml
ros2 param set /marlin_v3/recorder record true
```

A restart forgets these. What `start` launches has its arguments in `~/.config/thalassic/launch_arguments`, one a line: `mission:=competition`, `role:=SEARCH`, `start_heading:=3.1416`. `pixi run -e jetson ros2 launch sub_bringup vehicle_launch.py --show-args` lists them all.

These run on the vehicle, over SSH. A laptop looks for ROS nodes on itself only, so that no simulator can start the vehicle: `THALASSIC_DISCOVERY=SUBNET pixi shell` reaches it from there.

[First pool day](https://sw.avbotz.com/thalassic/first-pool-day/) is what the 2027 stack still needs from the vehicle and the water, [Competition day](https://sw.avbotz.com/thalassic/competition-day/) what the crew types at the dock, and [A new season](https://sw.avbotz.com/thalassic/new-season/) what to change when the next handbook comes out.

## Layout

| Folder | |
| --- | --- |
| `src/sub_bringup` | The vehicle's launch files and settings, its recorder, and the checks before a dive |
| `src/sub_description` | What the vehicle is, and what this season's game is: every size and position the others use |
| `src/sub_common` | How the Python nodes run, and ROS domains for their tests |
| `src/sub_mission` | The run, as behavior trees |
| `src/sub_control` | From "go there" to eight thrusters |
| `src/sub_vision` | From images to where the props are |
| `src/sub_drivers` | The board, the IMU, the DVL, the cameras |
| `src/sub_sim` | The pool, the props and the referee, and the launch file that puts the stack in there |
| `deploy`, `scripts` | Setting up a Jetson, copying code and recordings, CI's helpers |

The networks are trained in [remora](https://github.com/avbotz/remora), a repository of its own.

CI runs `pixi run lint`, `pixi run build`, `pixi run typecheck` and `pixi run test`: so should you before a pull request. It also flies a whole competition in the simulator, which has to score.
