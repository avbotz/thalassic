# shellcheck shell=bash

VEHICLE="${THALASSIC_VEHICLE:-avbotz@192.168.5.245}"
REMOTE=thalassic

die() {
  echo "$(basename "$0"): $*" >&2
  exit 1
}

choose_vehicle() { # [-h | --help | USER@HOST]
  case ${1:-} in
  -h | --help)
    usage
    exit
    ;;
  -*)
    usage >&2
    exit 2
    ;;
  ?*) VEHICLE=$1 ;;
  esac
}

connect() {
  TEMPORARY=$(mktemp -d)
  trap disconnect EXIT
  SSH=(ssh -o ControlMaster=auto -o ControlPath="$TEMPORARY/ssh" -o ControlPersist=60 -o ConnectTimeout=5)
  SSH+=(-o ServerAliveInterval=5 -o ServerAliveCountMax=4)
  "${SSH[@]}" "$VEHICLE" "test -d $REMOTE" || die "no ~/$REMOTE at $VEHICLE. Is the tether in? ping ${VEHICLE#*@}"
}

disconnect() {
  ssh -o ControlPath="$TEMPORARY/ssh" -O exit "$VEHICLE" 2>/dev/null || true
  rm -rf "$TEMPORARY"
}

there() { "${SSH[@]}" "$VEHICLE" "$@"; }

script_there() { # SCRIPT WORD ...
  local script=$1
  shift
  there "THALASSIC_ROOT=\$HOME/$REMOTE bash -s -- $*" <"$ROOT/scripts/$script"
}

uncommitted() { # PATH ...
  local file
  git diff HEAD --submodule=diff -- "$@"
  git ls-files --others --exclude-standard -z -- "$@" | while IFS= read -r -d '' file; do
    git diff --no-index -- /dev/null "$file" || true # 1: they differ
  done
}
