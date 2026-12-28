#!/usr/bin/env bash
set -euo pipefail

CHECK=0
case ${1:-} in
"") ;;
--check) CHECK=1 ;;
*)
  echo "usage: format.sh [--check]     formats every file this repository owns; --check only reports"
  [[ $1 == -h || $1 == --help ]]
  exit
  ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# --cached still lists a file that was deleted.
mapfile -t CC_FILES < <(
  git ls-files --cached --others --exclude-standard '*.c' '*.h' '*.cpp' '*.hpp' |
    while IFS= read -r file; do [ ! -e "$file" ] || printf '%s\n' "$file"; done
)

status=0
run() {
  echo "==> $1"
  shift
  "$@" || status=1
}

if [ "$CHECK" -eq 1 ]; then
  run "ruff format" ruff format --check
  run "ruff check" ruff check
  run "clang-format" clang-format --dry-run --Werror "${CC_FILES[@]}"
  run "shfmt" shfmt -l scripts deploy
  [ "$status" -eq 0 ] || printf '\nFormatting or lint problems.\n' >&2
else
  run "ruff format" ruff format
  run "ruff check --fix" ruff check --fix
  run "clang-format -i" clang-format -i "${CC_FILES[@]}"
  run "shfmt" shfmt -w scripts deploy
fi

exit "$status"
