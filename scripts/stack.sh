#!/usr/bin/env bash
# Starts and ends the ROS stack so that it outlives the terminal, the SSH session and the tether.

set -euo pipefail

usage() {
  cat <<'EOF'
usage: stack.sh COMMAND

  start [TARGET] [NAME:=VALUE ...]
             in the background: as thalassic.service if setup.sh installed it, else on its own.
             TARGET is a launch file, pool_test on the vehicle and sim elsewhere
  stop       as Ctrl-C does it, and waits until everything has ended
  restart    stop, then start
  status     what runs, and what the next start runs; exit status 3 if no launch runs
  logs       follows its log; options go to journalctl, such as --since "10 min ago"
  still      exit status 0 if the vehicle cannot move: no stack runs, or it is killed
  reset      ends every process of this checkout's stacks, however it hangs, and clears the shared
             memory that nothing uses any more
  run [TARGET] [NAME:=VALUE ...]
             in the foreground: what the service runs

start and run take their launch arguments from ~/.config/thalassic/run.env, which run_config writes.
EOF
}

# The real path, which its processes are started from, if ~/thalassic is a link to another disk
ROOT="$(cd "${THALASSIC_ROOT:-$(dirname "${BASH_SOURCE[0]}")/..}" && pwd -P)"
ENVIRONMENTS="$ROOT/.pixi/envs"
UNFINISHED="$ROOT/install/deployed/unfinished" # deploy-vehicle.sh's
RUN_ENV="${THALASSIC_RUN_ENV:-$HOME/.config/thalassic/run.env}"
SHM="${THALASSIC_SHM:-/dev/shm}" # these are for the tests, but the root is also deploy.sh's
SERVICE=thalassic.service

environment=default target=sim task="pixi run"
if [ -e "${TEGRA_RELEASE:-/etc/nv_tegra_release}" ]; then
  environment=jetson target=pool_test task="pixi run -e jetson"
fi

die() {
  echo "stack: $*" >&2
  exit 1
}

# This checkout's nodes and ros2 commands, "<pid> <node|ros2|daemon|run> <program>" each, by the exact path that each was
# started from; `run` is this script, about to become a launch. The environment's other programs, such as a compiler or
# an editor's server, are not the stack.
processes() {
  local entry kind program with words
  for entry in /proc/[0-9]*; do
    mapfile -d '' -t words 2>/dev/null <"$entry/cmdline" || continue
    # The program, or its interpreter and then the program
    for program in "${words[@]:0:2}"; do
      case $program in
      "$ROOT"/install/lib/*) kind=node with="" ;;
      "$ROOT"/scripts/stack.sh) kind=run with="/stack.sh run " ;;
      "$ENVIRONMENTS"/*/bin/ros2) kind=ros2 with="" ;;
      "$ENVIRONMENTS"/*/lib/*) kind=node with=" --ros-args " ;;
      "$ENVIRONMENTS"/*/bin/python*) kind=daemon with=" --name ros2-daemon " ;;
      *) continue ;;
      esac
      [[ " ${words[*]} " == *"$with"* ]] || continue
      echo "${entry#/proc/} $kind $program"
      break
    done
  done
}

nodes() { processes | awk '$2 == "node"'; }

launches() { # the pids of its ros2 launch processes
  local pid program words
  while read -r pid _ program; do
    mapfile -d '' -t words 2>/dev/null <"/proc/$pid/cmdline" || continue
    [ "${program##*/} ${words[2]:-}" != "ros2 launch" ] || echo "$pid"
  done < <(processes)
}

pids() { processes | cut -d ' ' -f 1; }

# Waits up to $1 seconds for the output of the command $2 to be empty.
until_none() {
  local end=$((SECONDS + $1))
  while [ -n "$($2)" ]; do
    ((SECONDS < end)) || return 1
    sleep 0.2
  done
}

service() { systemctl show --property "$1" --value "$SERVICE" 2>/dev/null || true; }
installed() { [ "$(service WorkingDirectory)" = "$ROOT" ]; }
active() { installed && [[ $(service ActiveState) != @(inactive|failed) ]]; }

end_launches() {
  if active; then
    echo "stopping $SERVICE"
    systemctl stop "$SERVICE"
  fi
  local found
  found=$(launches)
  [ -n "$found" ] || return 0
  # SIGINT is the only signal at which launch ends its nodes: in 10 s at most, then it kills them.
  echo "interrupting ros2 launch (process ${found//$'\n'/, })"
  local pid
  for pid in $found; do
    # In a terminal, launch takes it that Ctrl-C has reached its nodes too, which are in its process group.
    if [[ $(readlink "/proc/$pid/fd/0") == /dev/@(pts|tty)* ]]; then
      pid=-$(ps -o pgid= -p "$pid" | tr -d ' ')
    fi
    kill -INT -- "$pid" 2>/dev/null || true
  done
  until_none 15 launches || echo "ros2 launch does not end" >&2
}

orphans() { # says which nodes run without a launch, if any do
  local left
  left=$(nodes)
  [ -n "$left" ] || return 1
  echo "still running, from an earlier launch or started by hand:"$'\n'"$left"$'\n'"$task reset ends them"
}

stop() {
  end_launches
  ! orphans >&2 || return 1
  echo "no stack runs on $(uname -n)"
}

reset() {
  end_launches
  local signal left
  for signal in INT TERM KILL; do
    left=$(processes)
    [ -n "$left" ] || break
    echo "SIG$signal to:"$'\n'"$left"
    # shellcheck disable=SC2046 # one word per pid
    kill "-$signal" $(cut -d ' ' -f 1 <<<"$left") 2>/dev/null || true
    until_none 4 pids || true
  done
  left=$(processes)
  clear_shared_memory
  [ -z "$left" ] || die "these do not end (another user's?):"$'\n'"$left"
  echo "nothing of this checkout's stacks runs"
}

# Fast DDS leaves these behind when a node dies. Deleted under a running node, that node goes deaf.
clear_shared_memory() {
  local file used removed=0 kept=0
  # Mapped, or only open: its lock files
  used=$(
    cat /proc/[0-9]*/maps 2>/dev/null | grep -oE "$SHM/(sem\.)?fastrtps_[^ ]+" || true
    find /proc/[0-9]*/fd -lname "$SHM/*fastrtps_*" -printf '%l\n' 2>/dev/null || true
  )
  for file in "$SHM"/fastrtps_* "$SHM"/sem.fastrtps_*; do
    [ -O "$file" ] || continue
    if grep -qxF "$file" <<<"$used"; then
      kept=$((kept + 1))
    else
      rm -f "$file"
      removed=$((removed + 1))
    fi
  done
  echo "shared memory: $removed files removed, $kept in use and kept"
}

saved() { # run.env as launch arguments, one per line; an empty value leaves the launch file's default
  [ -f "$RUN_ENV" ] || return 0
  local line key value
  while IFS= read -r line || [ -n "$line" ]; do
    # Blanks and small letters are no matter, as to run_config, which says what this makes of it: people write here too.
    [[ $line =~ ^[[:space:]]*([A-Za-z_]+)[[:space:]]*=[[:space:]]*(.*[^[:space:]]) ]] || continue
    key=${BASH_REMATCH[1]^^} value=${BASH_REMATCH[2]}
    if [ "$key" = COURSE_MAP ] && [[ $value == /* && ! -e $value ]]; then
      # A mission does without; launch would not start.
      echo "stack: no course map: $value is gone" >&2
      value=none
    elif [ "$target $key" = "sim START_HEADING" ] && [[ ${value,,} != *nan ]]; then
      # The simulator turns the vehicle itself, as the coin fell, and then tells the mission where the gate is.
      key=COIN_FLIP
      value=$(awk -v turn="${value#-}" 'BEGIN { print turn < 0.79 ? "none" : turn < 2.36 ? "heads" : "tails" }')
    fi
    echo "${key,,}:=$value"
  done <"$RUN_ENV"
}

# The vehicle's stack in the laptops' environment has no GPU, and is on a ROS domain where nobody looks for it.
own_environment() {
  [ "${PIXI_PROJECT_ROOT:-}" != "$ROOT" ] || [ "${PIXI_ENVIRONMENT_NAME:-$environment}" = "$environment" ] ||
    die "this is not the vehicle's environment. Say: $task $command"
}

activate() { # the environment, unless this is a pixi task
  [ "${PIXI_PROJECT_ROOT:-}" != "$ROOT" ] || [ -z "${CONDA_PREFIX:-}" ] || return 0
  local pixi hook
  pixi=$(PATH="$PATH:$HOME/.pixi/bin" command -v pixi) || die "no pixi: scripts/install.sh installs it"
  # As it is: neither the lock file nor the network is looked at.
  hook=$(cd "$ROOT" && "$pixi" shell-hook --as-is --shell bash --environment "$environment")
  set +eu
  eval "$hook"
  set -eu
}

# DDS only uses the addresses there are when a node starts, and at boot the vehicle's comes a little later.
await_address() {
  local address end=$((SECONDS + 10))
  address=$(sed -nE 's|^ *- ([0-9.]+)/[0-9]+ *$|\1|p' "$ROOT/deploy/jetson/files/60-thalassic-vehicle.yaml")
  until [[ $(ip -4 -oneline address show 2>/dev/null) == *" $address/"* ]]; do
    if ((SECONDS >= end)); then
      echo "stack: no $address after 10 s: a laptop will not see these nodes" >&2
      return
    fi
    sleep 0.5
  done
}

# Half of one version and half of another may drive in any way.
whole() {
  [ ! -e "$UNFINISHED" ] || die "a deploy was cut off here ($UNFINISHED). Deploy again, or go back: $task rollback"
}

split() { # the command line into target and arguments
  if [ $# -gt 0 ] && [[ $1 != *:=* ]]; then
    target=$1
    shift
  fi
  arguments=("$@")
}

run() {
  whole
  own_environment
  split "$@"
  [ "$target" = sim ] || await_address
  activate
  local choices
  mapfile -t choices < <(saved)
  echo "stack: $target ${choices[*]} ${arguments[*]}"
  cd "$ROOT"
  # exec: launch itself gets the service's SIGINT, not a shell or pixi around it. A script's background jobs ignore that
  # signal, and so would launch, at whose end only it ends the nodes.
  exec env --default-signal=INT PYTHONUNBUFFERED=1 \
    ros2 launch sub_bringup "${target}_launch.py" "${choices[@]}" "${arguments[@]}"
}

journal() { journalctl "$@" SYSLOG_IDENTIFIER=thalassic + UNIT="$SERVICE"; }

start() {
  whole
  installed || own_environment
  [ -z "$(launches)" ] || die "a stack is already running. $task restart starts it anew"
  # Two controllers would drive the same thrusters.
  ! orphans >&2 || return 1
  local since end up="" gone=0
  since=$(date '+%Y-%m-%d %H:%M:%S')
  if installed; then
    [ $# -eq 0 ] || die "$SERVICE has its launch arguments from $RUN_ENV: set them there"
    systemctl start "$SERVICE"
  else
    activate
    # A session of its own, and no terminal: nothing sends it SIGHUP.
    setsid --fork systemd-cat --identifier=thalassic "$ROOT/scripts/stack.sh" run "$@" </dev/null
  fi
  end=$((SECONDS + 60))
  while ((SECONDS < end && gone < 4)); do
    if [ -n "$(launches)" ] && [ -n "$(nodes)" ]; then
      # Launch may find an argument wrong with its first nodes already started, which it then ends.
      : "${up:=$SECONDS}"
      if ((SECONDS >= up + 4)); then
        echo "started. $task preflight checks it, $task logs follows it, $task stop ends it"
        return
      fi
    fi
    # systemd would try the same again and again.
    ! installed || [[ $(service SubState) != auto-restart* ]] || break
    # Neither of the two is there for a moment, before the first.
    gone=$((gone + 1))
    [ -z "$(processes | awk '$2 == "run"')$(launches)" ] || gone=0
    sleep 0.5
  done
  ! installed || systemctl stop "$SERVICE"
  # Its errors, which a page of traces may follow, and its last words
  journal --since "$since" --no-pager --output=cat | awk '
    { line[NR] = $0 }
    /\[(ERROR|FATAL)\]/ && found++ < 10 { shown[NR] = 1 }
    END { for (i = 1; i <= NR; i++) if (i in shown || i > NR - 10) print line[i] }' >&2 || true
  die "it did not start: see above, and $task logs"
}

# For scripts that change the code or the clock under it
still() {
  if [ -z "$(nodes)" ]; then
    echo "no stack runs on $(uname -n)"
    return
  fi
  activate
  python - <<'EOF'
import sys
import time

import rclpy
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from std_msgs.msg import Bool

rclpy.init()
node = rclpy.create_node("stack_still")
latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
heard, topics, end = {}, set(), time.monotonic() + 8.0
while time.monotonic() < end and "kill_switch" not in heard:
    for topic, _ in node.get_topic_names_and_types():
        name = topic.rpartition("/")[2]
        if name in ("kill_switch", "armed") and "/sim/" not in topic and topic not in topics:
            topics.add(topic)
            keep = lambda msg, name=name: heard.__setitem__(name, msg.data)
            node.create_subscription(Bool, topic, keep, latched)
    rclpy.spin_once(node, timeout_sec=0.1)
end = time.monotonic() + 0.5  # whether it is armed comes from another node
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.1)
if "kill_switch" not in heard:
    sys.exit("a stack runs, but does not say whether it is killed. If it is, end the stack there")
if not heard["kill_switch"] or heard.get("armed"):
    sys.exit("the vehicle is released: engage the kill switch")
print("a stack runs, killed")
EOF
}

status() {
  local found code=0
  found=$(launches)
  if active; then
    echo "$SERVICE is $(service ActiveState) since $(service ActiveEnterTimestamp), started again $(service NRestarts) times"
  fi
  if [ -n "$found" ]; then
    echo "running: ros2 launch is process ${found//$'\n'/, }, with $(nodes | wc -l) node processes"
  else
    orphans || echo "no stack runs on $(uname -n)"
    code=3
  fi
  if installed; then
    echo "at boot: $(service UnitFileState) (sudo systemctl enable or disable $SERVICE)"
  fi
  if [ -f "$ROOT/install/deployed/version" ]; then
    echo "code: $(cat "$ROOT/install/deployed/version")"
  fi
  (whole) 2>&1 || return "$code"
  echo "the next start runs: $target $(saved | tr '\n' ' ')"
  return "$code"
}

command=${1:-}
[ $# -eq 0 ] || shift
case $command in
start | run) "$command" "$@" ;;
stop | reset | status | still) "$command" ;;
restart)
  installed || own_environment
  stop
  start "$@"
  ;;
logs) journal --follow --lines=200 --output=cat "$@" ;;
-h | --help) usage ;;
*)
  usage >&2
  exit 2
  ;;
esac
