#!/usr/bin/env bash
# Copies the mission trees to the vehicle once sub_mission's tests pass on them.

set -euo pipefail

usage() {
  cat <<'EOF'
usage: sync-mission.sh [USER@HOST]      (pixi run sync-mission)

Tests sub_mission here, and copies src/sub_mission/sub_mission/resources to ~/thalassic at
avbotz@192.168.5.245 (or $THALASSIC_VEHICLE). Nothing is copied if a test fails, or if the vehicle's
sub_mission has other C++ than this checkout, so that the tests do not cover it.
The next release runs the new trees, and so does a mission that crashes and is started again. What they replace goes to ~/thalassic.edited there.
For all of the code: pixi run deploy
EOF
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck source=scripts/vehicle.sh
. "$ROOT/scripts/vehicle.sh"
cd "$ROOT"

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

echo "==> Testing sub_mission"
colcon build --packages-select sub_mission
# OFF: with the tether in, the test's nodes would join the vehicle's graph.
if ! ROS_AUTOMATIC_DISCOVERY_RANGE=OFF colcon test --packages-select sub_mission --return-code-on-test-failure; then
  colcon test-result --test-result-base build/sub_mission --verbose || true
  die "tests failed, nothing copied"
fi

connect

# The C++ the tests ran against, as one hash; run here and on the vehicle.
sources_hash='cd src/sub_mission/sub_mission && find src include -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum'
if [ "$(bash -c "$sources_hash")" != "$(there "cd $REMOTE && $sources_hash")" ]; then
  die "sub_mission's C++ on $VEHICLE differs from this checkout's, so these tests do not cover what it runs." \
    "Nothing copied; pixi run deploy brings it in line"
fi

echo "==> Copying src/sub_mission/sub_mission/resources to $VEHICLE"
# --delete: a leftover tree on the vehicle could replace a tested one by ID.
# --checksum, no -t: a file only a checkout touched is not sent.
# --backup: somebody may have edited one of them there. Seen from the folder it copies to.
replaced=$REMOTE.edited/$(date +%Y-%m-%d_%H-%M-%S)
changes=$(rsync -rl --checksum --delete --itemize-changes -e "${SSH[*]}" \
  --backup --backup-dir="../../../../../$replaced/src/sub_mission/sub_mission/resources" \
  src/sub_mission/sub_mission/resources/ "$VEHICLE:$REMOTE/src/sub_mission/sub_mission/resources/")
if [ -z "$changes" ]; then
  echo "already up to date"
else
  printf '%s\n' "$changes"
  echo "what these replaced or deleted, if anything, is in ~/$replaced"
  {
    echo "sync-mission brought src/sub_mission/sub_mission/resources of $(git describe --always), changed by:"
    uncommitted src/sub_mission/sub_mission/resources
  } | there "[ ! -e $REMOTE/install/deployed/version ] || cat >>$REMOTE/install/deployed/changes.diff"
fi

if grep -q '^<f+++++++++ ' <<<"$changes"; then
  echo "==> Building sub_mission on $VEHICLE to link the new files"
  # Not a login shell, so pixi is not on the PATH yet.
  there "cd $REMOTE && PATH=\$HOME/.pixi/bin:\$PATH pixi run --frozen -e jetson colcon build --packages-select sub_mission"
fi

echo "sync-mission: done; under restart, the next release runs these trees"
