#!/usr/bin/env bash
# Launches the stack with the settings that run_config saved, and cleans up after one that hangs.
# On the vehicle systemd runs it: deploy/jetson/files/thalassic.service.

set -euo pipefail

usage() {
  cat <<'EOF'
usage: stack.sh run [TARGET] [NAME:=VALUE ...]
             launches it in this terminal, as thalassic.service does on the vehicle, with the
             launch arguments in ~/.config/thalassic/run.env, which run_config writes.
             TARGET is a launch file, pool_test on the vehicle and sim elsewhere
       stack.sh idle
             exit status 0 if no process of this checkout's stacks runs; else it lists them
       stack.sh reset
             ends them all, however they hang, and clears the shared memory that nothing uses
EOF
}

# deploy.sh runs this over SSH from its standard input, where only THALASSIC_ROOT says which checkout is meant.
# pwd -P: command lines have the real path, also if ~/thalassic is a link to another disk.
ROOT="$(cd "${THALASSIC_ROOT:-$(dirname "${BASH_SOURCE[0]}")/..}" && pwd -P)"
RUN_ENV="$HOME/.config/thalassic/run.env"
UNFINISHED="$ROOT/install/deployed/unfinished" # there while deploy.sh copies and builds

# This checkout's processes, as a regular expression for the command lines that pgrep --full sees
INTERPRETER="([^ ]+ )?" # python, before the path of a script
OUR_NODES="$ROOT/install/lib/"
OTHER_NODES="$ROOT/[.]pixi/envs/[^ ]+ --ros-args" # of ROS's own packages
LAUNCHES="$ROOT/[.]pixi/envs/[^ ]+/bin/ros2 launch "
PROCESSES="^$INTERPRETER($OUR_NODES|$OTHER_NODES|$LAUNCHES)"

environment=default target=sim pixi_run="pixi run"
if [ -e "${TEGRA_RELEASE:-/etc/nv_tegra_release}" ]; then
  environment=jetson target=pool_test pixi_run="pixi run -e jetson"
fi

die() {
  echo "stack: $*" >&2
  exit 2 # which thalassic.service does not try again
}

idle() {
  local status=0
  pgrep --list-full --full "$PROCESSES" || status=$?
  # 0: it found some, 1: none, else: it failed
  [ "$status" -eq 1 ] ||
    die "these still run on $(uname -n). To end them: Ctrl-C, pixi run -e jetson stop, or $pixi_run reset"
}

activate() { # the pixi environment
  if [ "${PIXI_PROJECT_ROOT:-}" = "$ROOT" ]; then
    return # a pixi task or a pixi shell has done it
  fi
  local pixi hook
  pixi=$(PATH="$PATH:$HOME/.pixi/bin" command -v pixi) || die "no pixi: scripts/install.sh installs it"
  # As it is: neither the lock file nor the network is looked at.
  hook=$(cd "$ROOT" && "$pixi" shell-hook --as-is --shell bash --environment "$environment")
  set +eu # ROS's own scripts are not written for it
  eval "$hook"
  set -eu
}

coin_flip() { # BEARING of the gate from the vehicle [rad]: "none" within 45 degrees of ahead, "tails" beyond 135
  awk -v bearing="${1#-}" 'BEGIN { print bearing < 0.79 ? "none" : bearing < 2.36 ? "heads" : "tails" }'
}

saved_arguments() { # run.env as launch arguments, one per line
  [ -f "$RUN_ENV" ] || return 0
  local line key value
  while IFS= read -r line || [ -n "$line" ]; do
    # Skips comments and empty values. As loose about blanks and case as run_config, because people edit the file too.
    [[ $line =~ ^[[:space:]]*([A-Za-z_]+)[[:space:]]*=[[:space:]]*(.*[^[:space:]]) ]] || continue
    key=${BASH_REMATCH[1]^^} value=${BASH_REMATCH[2]}
    if [ "$key" = COURSE_MAP ] && [[ $value == /* && ! -e $value ]]; then
      # A mission does without; launch would not start.
      echo "stack: no course map: $value is gone" >&2
      value=none
    elif [ "$target $key" = "sim START_HEADING" ] && [[ ${value,,} != *nan ]]; then
      # START_HEADING is the gate's bearing. At the pool the crew has turned the vehicle away from it, as the coin fell;
      # the simulator turns it by itself, given the coin flip.
      key=COIN_FLIP
      value=$(coin_flip "$value")
    fi
    echo "${key,,}:=$value"
  done <"$RUN_ENV"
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

run() {
  # Half of one version with half of another may do anything.
  [ ! -e "$UNFINISHED" ] || die "a deploy was cut off here ($UNFINISHED). Deploy again"
  # On the vehicle without -e jetson: no GPU, and a ROS domain where nobody looks for it.
  [ "${PIXI_ENVIRONMENT_NAME:-$environment}" = "$environment" ] ||
    die "this is the laptops' environment. Say: $pixi_run start"
  if [ $# -gt 0 ] && [[ $1 != *:=* ]]; then
    target=$1
    shift
  fi
  [ "$environment" != jetson ] || await_address
  activate
  local saved
  mapfile -t saved < <(saved_arguments)
  echo "stack: $target ${saved[*]} $*"
  cd "$ROOT"
  export PYTHONUNBUFFERED=1
  # exec: systemd's SIGINT has to reach launch itself, which ends its nodes at it.
  exec ros2 launch sub_bringup "${target}_launch.py" "${saved[@]}" "$@"
}

reset() {
  [ "$environment" != jetson ] || systemctl stop thalassic || true
  local signal
  for signal in INT TERM KILL; do
    pkill --signal "$signal" --full "$PROCESSES" || break # none is left
    sleep 4
  done
  activate
  ros2 daemon stop || true # it would go on listing the dead nodes
  fastdds shm clean || true
  idle # exits if some are left
  echo "nothing of this checkout's stacks runs"
}

command=${1:-}
[ $# -eq 0 ] || shift
case $command in
run) run "$@" ;;
idle | reset) "$command" ;;
-h | --help) usage ;;
*)
  usage >&2
  exit 2
  ;;
esac
