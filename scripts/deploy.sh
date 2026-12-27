#!/usr/bin/env bash
# Copies this checkout to the vehicle over the tether, without the internet, and builds it there.

set -euo pipefail

usage() {
  cat <<'EOF'
usage: deploy.sh [USER@HOST]      (pixi run deploy)
       deploy.sh --pack           with internet: gets the vehicle's packages, for later

Copies src, scripts, deploy, the weights and the pixi and colcon files to ~/thalassic at
avbotz@192.168.5.245 (or $THALASSIC_VEHICLE), committed or not, and builds there. It refuses while a
stack runs there. What it replaces or deletes goes to ~/thalassic.edited there.
If the copying or the build fails, no stack starts there until a deploy succeeds. To go back, deploy
an earlier commit; if its pixi.lock differs, the vehicle needs that one's packages again, as below.

After a change of pixi.lock the vehicle needs new packages. A deploy downloads them first if they are
not here yet: without internet at the vehicle, run --pack before, where there is.
After a change in deploy/, run sudo deploy/jetson/setup.sh on the vehicle.
EOF
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PACKAGES="$ROOT/.cache/jetson"
SOURCES=(src scripts deploy weights/manifest.toml colcon.meta colcon_defaults.yaml pixi.lock pixi.toml)
DEPLOYED=install/deployed # notes about the deploy, which sub_bringup's workspace.py reads there
# Has the vehicle's address, and connect, there and die
# shellcheck source=scripts/vehicle.sh
. "$ROOT/scripts/vehicle.sh"
cd "$ROOT"

step() { echo "==> $*"; }

pack() {
  step "Getting the packages of the jetson environment, 2 to 3 GB"
  PIXI_CACHE_DIR="$PACKAGES" pixi install --frozen --environment jetson --platform jetson &&
    cp pixi.lock "$PACKAGES/pixi.lock" # for is_packed
}

if [ $# -gt 1 ]; then
  usage >&2
  exit 2
fi
case ${1:-} in
-h | --help)
  usage
  exit
  ;;
--pack)
  pack
  exit
  ;;
-*)
  usage >&2
  exit 2
  ;;
?*) VEHICLE=$1 ;;
esac

is_packed() { cmp --silent pixi.lock "$PACKAGES/pixi.lock"; }

copy_packages() {
  step "Copying the packages"
  there "mkdir -p $REMOTE/.cache/jetson"
  rsync --archive -e "${SSH[*]}" "$PACKAGES/" "$VEHICLE:$REMOTE/.cache/jetson/"
}

list_ignored() { # what git ignores here, as rsync's patterns: /src/package/file
  git ls-files --others --ignored --exclude-standard --directory src scripts deploy | sed 's|^|/|'
  # shellcheck disable=SC2016 # expanded by git's shell, in each submodule
  git submodule --quiet foreach --recursive \
    'git ls-files --others --ignored --exclude-standard --directory | sed "s|^|/$displaypath/|"'
}

copy() {
  local backup
  backup=$REMOTE.edited/$(date +%Y-%m-%d_%H-%M-%S)
  step "Copying to $VEHICLE. What this replaces or deletes goes to ~/$backup there"
  # No --times: a changed file gets the time of its arrival, so make sees that it is newer than the last build.
  # weights/*.onnx, not weights: --delete cleans whole folders, and the vehicle may have models of its own.
  # --backup-dir is seen from the folder that this copies to.
  rsync --recursive --links --perms --checksum --relative --delete --itemize-changes -e "${SSH[*]}" \
    --exclude=.git --exclude=__pycache__ --exclude='*.egg-info' --exclude-from="$TEMPORARY/ignored" \
    --backup --backup-dir="../$backup" \
    "${SOURCES[@]}" weights/*.onnx "$VEHICLE:$REMOTE/"
}

record_version() { # for the bags and preflight, into the folder $1
  local version
  mkdir "$1"
  date +%s >"$1/date"
  uncommitted "${SOURCES[@]}" >"$1/changes.diff"
  version=$(git describe --always)
  # The hash tells several uncommitted versions of one commit apart.
  [ ! -s "$1/changes.diff" ] || version+=-dirty.$(sha256sum <"$1/changes.diff" | cut -c 1-6)
  echo "$version" >"$1/version"
}

build() {
  there "set -e
    cd $REMOTE
    export PATH=\$HOME/.pixi/bin:\$PATH
    [ ! -d .cache/jetson ] || export PIXI_CACHE_DIR=\$PWD/.cache/jetson
    pixi install --frozen -e jetson
    pixi run --frozen -e jetson build
    # Its own commit, not the deployed one: another one later means that somebody checked something out there.
    git rev-parse HEAD >$DEPLOYED/vehicle_head || true
    rm -f $DEPLOYED/unfinished"
}

missing=$(git submodule status --recursive | sed -n 's/^-[^ ]* //p')
[ -z "$missing" ] || die "submodules are missing (git submodule update --init --recursive): ${missing//$'\n'/, }"
python3 scripts/fetch_weights.py --check >/dev/null || die "weights are missing or old: pixi run fetch-weights"

connect
# Not by its exit status, which is the same if nodes are left without a launch.
[[ $(script_there stack.sh status || true) == *"no stack runs"* ]] ||
  die "a stack runs at $VEHICLE, and nothing was changed. End it there: pixi run -e jetson stop"
if ! there "cat $REMOTE/pixi.lock" | cmp --silent - pixi.lock; then
  is_packed || pack || die "the vehicle needs the packages of this pixi.lock. Where there is internet: pixi run deploy --pack"
  copy_packages
fi

HALF="the vehicle may have half of it, and starts no stack until a deploy succeeds"
list_ignored >"$TEMPORARY/ignored"
record_version "$TEMPORARY/deployed"
# stack.sh starts nothing while this file is there.
there "mkdir -p $REMOTE/$DEPLOYED && touch $REMOTE/$DEPLOYED/unfinished"
copy || die "$HALF"
# --checksum: by size and time alone, two records of the same second look the same.
rsync --recursive --checksum -e "${SSH[*]}" "$TEMPORARY/deployed/" "$VEHICLE:$REMOTE/$DEPLOYED/" || die "$HALF"
step "Building there"
build || die "$HALF"
echo "deployed $(cat "$TEMPORARY/deployed/version"). Start it there: pixi run -e jetson start"
