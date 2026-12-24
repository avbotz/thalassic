#!/usr/bin/env bash
# Copies the mission trees to the vehicle once sub_mission's tests pass on them.

set -euo pipefail

usage() {
  cat <<'EOF'
usage: sync-mission.sh [USER@HOST] [--overwrite]      (pixi run sync-mission)

Tests sub_mission here, and copies src/sub_mission/resources to ~/thalassic at avbotz@192.168.5.245
(or $THALASSIC_VEHICLE). Nothing is copied if a test fails, if the vehicle's sub_mission has other
C++ than this checkout, so that the tests do not cover it, or while the vehicle is released.
The next release runs the new trees. What they replace goes to ~/thalassic.edited there.
For all of the code: pixi run deploy

  --overwrite   also when another laptop's sync-mission brought trees that this checkout does not have
EOF
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck source=scripts/vehicle.sh
. "$ROOT/scripts/vehicle.sh"
cd "$ROOT"

overwrite=""
for argument in "$@"; do
  case $argument in
  -h | --help)
    usage
    exit
    ;;
  --overwrite) overwrite=yes ;;
  -*)
    usage >&2
    exit 2
    ;;
  *) VEHICLE=$argument ;;
  esac
done

echo "==> Testing sub_mission"
colcon build --packages-select sub_mission
# OFF: with the tether in, the test's nodes would join the vehicle's graph.
if ! ROS_AUTOMATIC_DISCOVERY_RANGE=OFF colcon test --packages-select sub_mission --return-code-on-test-failure; then
  colcon test-result --test-result-base build/sub_mission --verbose || true
  die "tests failed, nothing copied"
fi

connect
require_still

facts=$(script_there deploy-vehicle.sh look) || die "cannot tell what is there: see above"
theirs=$(others_trees "$facts")
if [ -n "$theirs" ] && [ -z "$overwrite" ]; then
  echo "The vehicle has trees that are not in this checkout:" >&2
  echo "  ${theirs//$'\n'/$'\n'  }" >&2
  die "nothing copied. Take over what is worth keeping (scp $VEHICLE:$REMOTE/<file> <file>), then add --overwrite"
fi

# The C++ the tests ran against, as one hash; run here and on the vehicle.
sources_hash='cd src/sub_mission && find src include -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum'
if [ "$(bash -c "$sources_hash")" != "$(there "cd $REMOTE && $sources_hash")" ]; then
  die "sub_mission's C++ on $VEHICLE differs from this checkout's, so these tests do not cover what it runs." \
    "Nothing copied; pixi run deploy brings it in line"
fi

echo "==> Copying src/sub_mission/resources to $VEHICLE"
# --delete: a leftover tree on the vehicle could replace a tested one by ID.
# --checksum, no -t: a file only a checkout touched is not sent.
# --backup: somebody may have edited one of them there. Seen from the folder it copies to.
replaced=$REMOTE.edited/$(date +%Y-%m-%d_%H-%M-%S)
changes=$(rsync -rl --checksum --delete --itemize-changes -e "${SSH[*]}" \
  --backup --backup-dir="../../../../$replaced/src/sub_mission/resources" \
  src/sub_mission/resources/ "$VEHICLE:$REMOTE/src/sub_mission/resources/")
if [ -z "$changes" ]; then
  echo "already up to date"
else
  printf '%s\n' "$changes"
  echo "what these replaced or deleted, if anything, is in ~/$replaced"
  {
    echo "sync-mission brought src/sub_mission/resources of $(git describe --always), changed by:"
    uncommitted src/sub_mission/resources
  } | there "[ ! -e $REMOTE/install/deployed/files ] || cat >>$REMOTE/install/deployed/changes.diff"
  script_there deploy-vehicle.sh synced "$(printf %q "$ME")"
fi

if grep -q '^<f+++++++++ ' <<<"$changes"; then
  echo "==> Building sub_mission on $VEHICLE to link the new files"
  # Not a login shell, so pixi is not on the PATH yet.
  there "cd $REMOTE && PATH=\$HOME/.pixi/bin:\$PATH pixi run --frozen -e jetson colcon build --packages-select sub_mission"
fi

echo "sync-mission: done; under restart, the next release runs these trees"
