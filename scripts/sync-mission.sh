#!/usr/bin/env bash
# Copies the mission trees to the vehicle once sub_mission's tests pass on them.
#
#   pixi run sync-mission                  to avbotz@192.168.5.245
#   pixi run sync-mission user@host        to another vehicle

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

VEHICLE="${1:-avbotz@192.168.5.245}"
REMOTE=thalassic # relative to the vehicle user's home

echo "==> Testing sub_mission"
colcon build --packages-select sub_mission
# OFF: with the tether in, the test's nodes would join the vehicle's graph.
if ! ROS_AUTOMATIC_DISCOVERY_RANGE=OFF colcon test --packages-select sub_mission --return-code-on-test-failure; then
  colcon test-result --test-result-base build/sub_mission --verbose || true
  echo "sync-mission: tests failed, nothing copied" >&2
  exit 1
fi

# One connection (one password prompt) for every ssh and rsync below.
control=$(mktemp -d)
trap 'ssh -o ControlPath="$control/ssh" -O exit "$VEHICLE" 2>/dev/null || true; rm -rf "$control"' EXIT
SSH=(ssh -o ControlMaster=auto -o ControlPath="$control/ssh" -o ControlPersist=60 -o ConnectTimeout=5)

# The C++ the tests ran against, as one hash; run here and on the vehicle.
sources_hash='cd src/sub_mission && find src include -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum'
if [ "$(bash -c "$sources_hash")" != "$("${SSH[@]}" "$VEHICLE" "cd $REMOTE && $sources_hash")" ]; then
  echo "sync-mission: sub_mission's C++ on $VEHICLE differs from this checkout's, so these tests do not" \
    "cover what it runs. Bring the vehicle's code in line and build it there first; nothing copied" >&2
  exit 1
fi

echo "==> Copying src/sub_mission/resources to $VEHICLE"
# --delete: a leftover tree on the vehicle could replace a tested one by ID.
# --checksum, no -t: a file only a checkout touched is not sent.
changes=$(rsync -rl --checksum --delete --itemize-changes -e "${SSH[*]}" \
  src/sub_mission/resources/ "$VEHICLE:$REMOTE/src/sub_mission/resources/")
if [ -z "$changes" ]; then
  echo "already up to date"
else
  printf '%s\n' "$changes"
fi

if grep -q '^<f+++++++++ ' <<<"$changes"; then
  echo "==> Building sub_mission on $VEHICLE to link the new files"
  # Not a login shell, so pixi is not on the PATH yet.
  "${SSH[@]}" "$VEHICLE" "cd $REMOTE && PATH=\$HOME/.pixi/bin:\$PATH pixi run --frozen -e jetson colcon build --packages-select sub_mission"
fi

echo "sync-mission: done; under restart, the next release runs these trees"
