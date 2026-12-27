#!/usr/bin/env bash
# Launches the vehicle's stack, for systemd (deploy/jetson/files/thalassic.service), and cleans up after one that hangs.

set -euo pipefail

usage() {
  cat <<'EOF'
usage: stack.sh run
             launches vehicle_launch.py as thalassic.service does, with the arguments in
             ~/.config/thalassic/launch_arguments, a line for each: mission:=competition
       stack.sh idle
             exit status 0 if no process of this checkout's stacks runs; else it lists them
       stack.sh reset
             ends them all, however they hang, and clears the shared memory that nothing uses
EOF
}

# deploy.sh runs this over SSH from its standard input, where only THALASSIC_ROOT says which checkout is meant.
# pwd -P: command lines have the real path, also if ~/thalassic is a link to another disk.
ROOT="$(cd "${THALASSIC_ROOT:-$(dirname "${BASH_SOURCE[0]}")/..}" && pwd -P)"
LAUNCH_ARGUMENTS="$HOME/.config/thalassic/launch_arguments"
UNFINISHED="$ROOT/install/deployed/unfinished" # there while deploy.sh copies and builds

# This checkout's processes, as a regular expression for the command lines that pgrep --full sees
INTERPRETER="([^ ]+ )?" # python, before the path of a script
OUR_NODES="$ROOT/install/lib/"
OTHER_NODES="$ROOT/[.]pixi/envs/[^ ]+ --ros-args" # of ROS's own packages
LAUNCHES="$ROOT/[.]pixi/envs/[^ ]+/bin/ros2 (launch|bag record) "
PROCESSES="^$INTERPRETER($OUR_NODES|$OTHER_NODES|$LAUNCHES)"

environment=default pixi_run="pixi run"
if [ -e "${TEGRA_RELEASE:-/etc/nv_tegra_release}" ]; then
  environment=jetson pixi_run="pixi run -e jetson"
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
  [ "$environment" != jetson ] || await_address
  activate
  local arguments
  # Without comments, blank lines and the blanks around the others
  mapfile -t arguments < <(sed -E '/^\s*(#|$)/d; s/^\s+|\s+$//g' "$LAUNCH_ARGUMENTS" 2>/dev/null)
  echo "stack: ${arguments[*]}"
  cd "$ROOT"
  export PYTHONUNBUFFERED=1
  # exec: systemd's SIGINT has to reach launch itself, which ends its nodes at it.
  exec ros2 launch sub_bringup vehicle_launch.py "${arguments[@]}"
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

case ${1:-} in
run | idle | reset) "$1" ;;
-h | --help) usage ;;
*)
  usage >&2
  exit 2
  ;;
esac
