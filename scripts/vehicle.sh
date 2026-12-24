# Sourced by the scripts that reach the vehicle from a laptop. One SSH connection, so one password, for all they do.
# They set ROOT, this checkout, before.
# shellcheck shell=bash

VEHICLE="${THALASSIC_VEHICLE:-avbotz@192.168.5.245}"
REMOTE=thalassic # the checkout there, from its user's home
# shellcheck disable=SC2034 # those scripts use it
ME="$(id -un)@$(uname -n)"

die() {
  echo "$(basename "$0"): $*" >&2
  exit 1
}

connect() {
  control=$(mktemp -d)
  trap disconnect EXIT
  SSH=(ssh -o ControlMaster=auto -o ControlPath="$control/ssh" -o ControlPersist=60 -o ConnectTimeout=5)
  SSH+=(-o ServerAliveInterval=5 -o ServerAliveCountMax=4) # a tether that was pulled is noticed in 20 s, not in 15 min
  "${SSH[@]}" "$VEHICLE" "test -d $REMOTE" || die "no ~/$REMOTE at $VEHICLE. Is the tether in? ping ${VEHICLE#*@}"
}

disconnect() {
  ssh -o ControlPath="$control/ssh" -O exit "$VEHICLE" 2>/dev/null || true
  rm -rf "$control"
}

there() { "${SSH[@]}" "$VEHICLE" "$@"; }

# Runs one of this checkout's scripts there and on the checkout there, whose own may be an older one or none.
script_there() { # SCRIPT WORD ...
  local script=$1
  shift
  there "THALASSIC_ROOT=\$HOME/$REMOTE bash -s -- $*" <"$ROOT/scripts/$script"
}

# What runs there is not changed under a vehicle that could be moving.
require_still() {
  script_there stack.sh still || die "nothing was changed at $VEHICLE"
}

# The trees there that another laptop's sync-mission brought, and that this checkout has not.
others_trees() { # what deploy-vehicle.sh's look printed
  local key value by=""
  while read -r key value; do
    case $key in
    missions_by) by=$value ;;
    tree)
      # As it is here, or in a commit that is, it is not lost.
      [ "$by" = "$ME" ] || [ "$(git hash-object "${value#*  }" 2>/dev/null)" = "${value%%  *}" ] ||
        git cat-file -e "${value%%  *}" 2>/dev/null || echo "${value#*  }, as $by synced it"
      ;;
    esac
  done <<<"$1"
}

# What is not committed here of the PATHs, as one diff; it goes into the vehicle's bags.
uncommitted() { # PATH ...
  local file
  git diff HEAD --submodule=diff -- "$@"
  git ls-files --others --exclude-standard -z -- "$@" | while IFS= read -r -d '' file; do
    git diff --no-index -- /dev/null "$file" || true # 1: they differ
  done
}
