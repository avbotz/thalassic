#!/usr/bin/env bash
# Deletes symlinks that --symlink-install left to deleted files.
# https://github.com/colcon/colcon-core/issues/633, https://github.com/colcon/colcon-core/issues/692

set -euo pipefail

if [ $# -gt 0 ]; then
  echo "usage: prune-symlinks.sh     removes the dangling symlinks in build/ and install/"
  [[ $1 == -h || $1 == --help ]]
  exit
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."

dirs=()

if [ -d "build" ]; then
  dirs+=("build")
fi

if [ -d "install" ]; then
  dirs+=("install")
fi

if [ ${#dirs[@]} -eq 0 ]; then
  echo "prune-symlinks: nothing to search"
  exit 0
fi

# -xtype l: missing target or loop. Null-delimited for the Spinnaker SDK's paths with spaces.
count=0
while IFS= read -r -d '' link; do
  echo "removing $link -> $(readlink "$link")"
  rm -f "$link"
  count=$((count + 1))
done < <(find "${dirs[@]}" -xtype l -print0)

echo "prune-symlinks: removed $count dangling symlink(s)"
