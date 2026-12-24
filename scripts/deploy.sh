#!/usr/bin/env bash
# Puts this checkout on the vehicle as it is, over the tether and without the internet, and builds it there.

set -euo pipefail

usage() {
  cat <<'EOF'
usage: deploy.sh [USER@HOST] [--overwrite]      (pixi run deploy)
       deploy.sh [USER@HOST] --rollback         brings back what the last deploy replaced
       deploy.sh --pack                         with internet: gets the vehicle's packages, for later

Copies the tracked and the new files, the submodules and the weights to ~/thalassic at
avbotz@192.168.5.245 (or $THALASSIC_VEHICLE), and builds there. It refuses while the vehicle is
released or armed. A stack that runs is stopped for it and started again after it. If the build
fails, the vehicle gets back what it had; if the tether is pulled, its stack does not start until
a deploy or a rollback is complete.

  --overwrite   also when the vehicle has work that this checkout does not: files changed there since
                the last deploy, trees that another laptop's sync-mission brought, or commits. The files
                are then kept in ~/thalassic.edited there

A pixi.lock that changes the vehicle's packages needs --pack once, where this laptop has internet.
What was not committed is recorded there as a diff, which each bag holds a copy of. Bags, maps, and
what only the vehicle has beside src/, scripts/ and deploy/, are never touched.
EOF
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PACKAGES="$ROOT/.cache/jetson"
# shellcheck source=scripts/vehicle.sh
. "$ROOT/scripts/vehicle.sh"
cd "$ROOT"

action=deploy overwrite=""
for argument in "$@"; do
  case $argument in
  -h | --help)
    usage
    exit
    ;;
  --rollback) action=rollback ;;
  --pack) action=pack ;;
  --overwrite) overwrite=yes ;;
  -*)
    usage >&2
    exit 2
    ;;
  *) VEHICLE=$argument ;;
  esac
done

step() { echo "==> $*"; }

HALF="the vehicle may have half of it, and then starts no stack. Deploy again, or go back: pixi run deploy --rollback
(or on the vehicle: pixi run -e jetson rollback)"

# The jetson environment's packages in a lock file, as one hash; the other environments may change without it.
packages_of() { awk '/^[^ ]/ { p = 0 } /^  [^ -]/ { p = /^  jetson:$/ } p' "$1" | sha256sum | cut -d ' ' -f 1; }

pack() {
  step "Getting the packages of the jetson environment, 2 to 3 GB"
  # Into a cache of their own: the vehicle's packages, all of them and nothing else, to copy as they are.
  PIXI_CACHE_DIR="$PACKAGES" pixi install --frozen --environment jetson --platform jetson || return
  packages_of pixi.lock >"$PACKAGES/lock"
  echo "packed in $PACKAGES: deploy takes them from there"
}

record_version() { # into the folder $1
  local version
  mkdir "$1"
  echo "$ME" >"$1/by"
  git rev-parse HEAD >"$1/commit"
  date +%s >"$1/date"
  uncommitted . ':!maps' >"$1/changes.diff" # the course maps that runs wrote here stay here
  version=$(git describe --always)
  # At the pool many versions follow each other without a commit.
  [ ! -s "$1/changes.diff" ] || version+=-dirty.$(sha256sum <"$1/changes.diff" | cut -c 1-6)
  echo "$version" >"$1/version"
}

ignored() { # what git ignores here, as rsync's patterns; but the weights go along
  {
    git ls-files --others --ignored --exclude-standard --directory
    # shellcheck disable=SC2016 # expanded by git's shell
    git submodule --quiet foreach --recursive \
      'git ls-files --others --ignored --exclude-standard --directory | sed "s|^|$displaypath/|"'
  } | sed '/^weights\//d; s|^|/|'
}

copy() {
  ignored >"$control/ignored" || return
  # No times: a file that differs gets the vehicle's time, so make builds it again, whatever time it had here.
  # protect: a data set or a model that only the vehicle has is not deleted there.
  rsync --recursive --links --perms --checksum --delete --itemize-changes \
    --exclude=.git --exclude=__pycache__ --exclude='*.egg-info' --exclude='/weights/*.old' --exclude='/weights/*.part' \
    --exclude=/.pixi --exclude=/.cache --exclude=/build --exclude=/install --exclude=/log --exclude=/bags --exclude=/maps \
    --exclude-from="$control/ignored" --filter='protect /*' --filter='protect /weights/*' \
    -e "${SSH[*]}" ./ "$VEHICLE:$REMOTE/" >"$control/changes" || return
  echo "$(wc -l <"$control/changes") files changed or deleted"
}

restart_if() { # it was running
  [ -z "$1" ] || script_there stack.sh start
}

deploy() {
  local missing facts key value theirs="" by="" commit="" missions_by="" pixi="" lock="" work=() running="" with=""
  missing=$(git submodule status --recursive | sed -n 's/^-[^ ]* //p')
  [ -z "$missing" ] || die "submodules are missing (git submodule update --init --recursive): ${missing//$'\n'/, }"
  # After a fetch that failed, git has a submodule without its files, and calls it up to date. The copying would delete
  # them on the vehicle. An error means that there is not even a commit.
  # shellcheck disable=SC2016 # expanded by git's shell
  missing=$(git submodule --quiet foreach --recursive \
    '[ -z "$(git diff --name-only --diff-filter=D HEAD 2>&1)" ] || echo "$displaypath"')
  [ -z "$missing" ] || die "files are missing in the submodules ${missing//$'\n'/, }. To get them:" \
    "git submodule update --init --recursive --force, which also throws away what was changed in any submodule." \
    "If you deleted them, commit that there"
  value=$(git submodule status --recursive | sed -nE 's/^\+[^ ]* ([^ ]*).*/\1/p')
  [ -z "$value" ] || echo "not at the commit that this checkout has for them, but as they are: ${value//$'\n'/, }"
  python3 scripts/fetch_weights.py --check >/dev/null || die "weights are missing or old: pixi run fetch-weights"

  connect
  # Another computer's checkout has somebody's work in it, which the copying would delete.
  # shellcheck disable=SC2016 # expanded there
  there 'test -e "${TEGRA_RELEASE:-/etc/nv_tegra_release}"' || die "$VEHICLE is not a Jetson"
  step "At $VEHICLE"
  require_still
  facts=$(script_there deploy-vehicle.sh look) || die "cannot tell what is there: see above"
  while read -r key value; do
    case $key in
    version) theirs=$value ;;
    pixi) pixi=$value ;;
    lock) lock=$value ;;
    by) by=$value ;;
    commit) commit=$value ;;
    missions_by) missions_by=$value ;;
    tree)
      # As it is here, or in a commit that is, it is not lost.
      [ "$missions_by" = "$ME" ] || [ "$(git hash-object "${value#*  }" 2>/dev/null)" = "${value%%  *}" ] ||
        git cat-file -e "${value%%  *}" 2>/dev/null || work+=("${value#*  }, as $missions_by synced it")
      ;;
    # As it is here, it is not lost: sync-mission may have copied it.
    edited) sha256sum --check --status <<<"$value" 2>/dev/null || work+=("${value#*  }") ;;
    esac
  done <<<"$facts"
  # Two laptops at the pool would undo each other's work without a word.
  if [ "$by" != "$ME" ]; then
    [ -z "$commit" ] || git merge-base --is-ancestor "$commit" HEAD 2>/dev/null ||
      work+=("commit $commit${by:+, deployed by $by}")
    [[ -z $by || $theirs != *-dirty* ]] || work+=("install/deployed/changes.diff: what $by deployed uncommitted")
  fi
  value=$(sed -nE 's/^requires-pixi = ">=([0-9.]+)"/\1/p' pixi.toml)
  if [ "$(printf '%s\n' "$value" "$pixi" | sort -V | head -n 1)" != "$value" ]; then
    die "the vehicle has pixi $pixi, and pixi.toml needs $value: connect it to the internet and run pixi self-update there"
  fi
  if [ ${#work[@]} -gt 0 ] && [ -z "$overwrite" ]; then
    echo "The vehicle has work that is not in this checkout:" >&2
    printf '  %s\n' "${work[@]:0:20}" >&2
    [ ${#work[@]} -le 20 ] || echo "  and $((${#work[@]} - 20)) more" >&2
    die "copy what is worth keeping (scp $VEHICLE:$REMOTE/<file> <file>; a commit: git pull $VEHICLE:$REMOTE)," \
      "then add --overwrite"
  fi
  if [ "$(there "cat '$lock'" | packages_of /dev/stdin)" != "$(packages_of pixi.lock)" ]; then
    with=packages
    if [ "$(cat "$PACKAGES/lock" 2>/dev/null)" != "$(packages_of pixi.lock)" ]; then
      echo "pixi.lock has other packages for the vehicle than it has now"
      pack || die "this laptop has no internet to get them. Where it has: pixi run deploy --pack"
    fi
  fi

  record_version "$control/deployed"
  step "$theirs -> $(cat "$control/deployed/version")"
  if script_there stack.sh status >/dev/null; then
    running=yes
    script_there stack.sh stop
  fi
  value=$(($(date +%s) - $(there "date +%s")))
  if ((value > 60 || value < -60)); then
    echo "its clock is ${value#-} s $([ "$value" -gt 0 ] && echo behind || echo ahead of) this one: its bags will be misdated. With the stack stopped:"
    echo "  ssh -t $VEHICLE sudo date -s @\$(date +%s)"
  fi
  script_there deploy-vehicle.sh keep || {
    restart_if "$running" || true
    die "not deployed, and nothing was changed"
  }
  trap 'echo; die "interrupted: $HALF"' INT
  if send "$with"; then
    step "The vehicle has $(cat "$control/deployed/version")"
    # What it installed is a copy, outside the checkout.
    ! grep -q ' deploy/' "$control/changes" || echo "deploy/ has changed: run sudo deploy/jetson/setup.sh there"
    restart_if "$running" || die "deployed, but the stack does not start: see above"
    echo "deployed. Check it there: pixi run -e jetson preflight. To undo it: pixi run deploy --rollback"
  else
    step "That failed: back to $theirs"
    script_there deploy-vehicle.sh rollback || die "$HALF"
    restart_if "$running" || true
    die "not deployed; the vehicle has what it had"
  fi
}

send() { # [packages]; its failure is the caller's to handle, so each step stops it by itself
  step "Copying" && copy || return
  rsync --recursive --ignore-times "$control/deployed/" -e "${SSH[*]}" "$VEHICLE:$REMOTE/install/deployed/" || return
  if [ -n "$1" ]; then
    step "Copying the packages" && there "mkdir -p $REMOTE/.cache/jetson" || return
    # What an earlier version needs stays there, for a rollback.
    rsync --archive -e "${SSH[*]}" "$PACKAGES/" "$VEHICLE:$REMOTE/.cache/jetson/" || return
  fi
  step "Building there" && script_there deploy-vehicle.sh build
}

case $action in
deploy) deploy ;;
pack) pack ;;
rollback)
  connect
  require_still
  running=""
  if script_there stack.sh status >/dev/null; then
    running=yes
    script_there stack.sh stop
  fi
  script_there deploy-vehicle.sh rollback || {
    [ $? -ne 255 ] || die "$HALF" # the connection was lost
    exit 1
  }
  restart_if "$running"
  ;;
esac
