#!/usr/bin/env bash
# Refuses to build with a clock that went back: make compares file times, so what was edited since would look older than
# what was built from it before, and be left out without a word. Run by pixi run build.

set -euo pipefail

if [ $# -gt 0 ]; then
  echo "usage: check-clock.sh     fails if something in build/ is from the future"
  [[ $1 == -h || $1 == --help ]]
  exit
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -d build ] || exit 0

future=$(find build -type f -newermt "@$(($(date +%s) + 60))" -print -quit)
if [ -n "$future" ]; then
  cat >&2 <<EOF
check-clock: it is $(date '+%Y-%m-%d %H:%M') by this computer's clock, but $future was built on $(date -r "$future" '+%Y-%m-%d %H:%M').
What was edited since the clock went back would not be built. Set it (with the stack stopped), touch what you edited,
and build again: sudo date -s '2027-08-01 09:30'
EOF
  exit 1
fi
