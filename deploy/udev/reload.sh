#!/usr/bin/env bash
# Puts the udev rules of this folder into effect.

set -euo pipefail

usage() {
  echo "usage: reload.sh     installs deploy/udev/*.rules and applies them to what is plugged in; asks for sudo"
}

case "$*" in
"") ;;
-h | --help)
  usage
  exit
  ;;
*)
  usage >&2
  exit 2
  ;;
esac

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
