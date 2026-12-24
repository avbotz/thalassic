#!/usr/bin/env bash
# Puts the udev rules of this folder into effect, as after measuring the front camera's focus.

set -euo pipefail

if [ $# -gt 0 ]; then
  echo "usage: reload.sh     installs deploy/udev/*.rules and applies them to what is plugged in; asks for sudo"
  [[ $1 == -h || $1 == --help ]]
  exit
fi

cd "$(dirname "${BASH_SOURCE[0]}")"
to="${SETUP_ROOT:-}/etc/udev/rules.d" # the tests install to another root

for rules in *.rules; do
  if cmp -s "$rules" "$to/$rules"; then
    echo "as before  $to/$rules"
  else
    sudo install -D -m 0644 "$rules" "$to/$rules"
    echo "installed  $to/$rules"
  fi
done
sudo udevadm control --reload-rules
sudo udevadm trigger
