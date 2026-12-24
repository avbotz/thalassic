#!/usr/bin/env bash
# The vehicle's half of deploy.sh, which runs it there. The rollback needs no laptop.

set -euo pipefail

usage() {
  cat <<'EOF'
usage: deploy-vehicle.sh COMMAND     on the vehicle

  look       prints what is deployed, and what was changed here since
  keep       copies this tree and its build to ~/thalassic.previous, which a rollback brings back
  build      installs the environment and builds, without the network. deploy.sh puts packages
             that were never here in .cache/jetson
  rollback   brings the previous tree back, with its build and its environment
  synced WHO takes the mission trees as they are for deployed: WHO's sync-mission brought them
  clean      removes all that a build made, but for the FLIR driver's SDK, which it would have to
             download again

What was edited here since the last deploy is copied to ~/thalassic.edited before it is replaced.
EOF
}

ROOT="$(cd "${THALASSIC_ROOT:-$(dirname "${BASH_SOURCE[0]}")/..}" && pwd -P)"
PREVIOUS="$ROOT.previous"
DEPLOYED=install/deployed
# There from the first file that a deploy or a rollback changes until its last: stack.sh starts nothing meanwhile.
UNFINISHED=$DEPLOYED/unfinished
TREES="  src/sub_mission/resources/" # in a list of sources

die() {
  echo "deploy: $*" >&2
  exit 1
}

cd "$ROOT"
export PATH="$PATH:$HOME/.pixi/bin"

# What is this computer's own, and stays as it is: these, and folders that git ignores, such as a data set
KEEP_OUT=(--exclude=/.git --exclude=/.pixi --exclude=/.cache --exclude=/bags --exclude=/maps --exclude=/log)
while read -r folder; do
  KEEP_OUT+=("--exclude=/${folder%/}")
done < <(git ls-files --others --ignored --exclude-standard --directory 2>/dev/null |
  grep '^[^/]*/$' | grep -vxE '(build|install|weights)/')

# As sub_bringup/workspace.py has it: what was deployed here, unless something else was checked out or pulled since
deployed() { [ -e $DEPLOYED/files ] && [ "$(cat $DEPLOYED/head)" = "$(git rev-parse HEAD 2>/dev/null)" ]; }

version() {
  if deployed; then
    cat $DEPLOYED/version
  else
    git describe --always --dirty 2>/dev/null || echo unknown
  fi
}

# "<sha256>  <file>" for each source that a deploy brings. Not by their times: this computer's clock may go back.
sources() {
  {
    find src scripts deploy "(" -name __pycache__ -o -name .pytest_cache -o -name '*.egg-info' ")" -prune -o -type f -print0
    printf '%s\0' pixi.toml pixi.lock colcon_defaults.yaml weights/manifest.toml
  } 2>/dev/null | xargs -0 sha256sum 2>/dev/null | LC_ALL=C sort || true # one of them may not be there
}

edited() { # the same for those that were changed or made here since the deploy, or since git's last commit
  if deployed; then
    LC_ALL=C comm -13 $DEPLOYED/files <(sources)
    return
  fi
  local changed='git diff --name-only --diff-filter=d HEAD; git ls-files --others --exclude-standard src scripts deploy'
  {
    eval "$changed"
    git submodule --quiet foreach --recursive "{ $changed . ; } | sed \"s|^|\$displaypath/|\""
  } 2>/dev/null | xargs --delimiter='\n' --no-run-if-empty sha256sum 2>/dev/null || true # a submodule is a folder
}

synced_trees() { # the same for the trees that sync-mission brought since
  [ ! -e $DEPLOYED/missions_by ] || LC_ALL=C comm -13 $DEPLOYED/trees <(sources | grep "$TREES")
}

save_edited() {
  local files to
  files=$({
    edited
    synced_trees
  } | cut -c 67- | sort -u)
  [ -n "$files" ] || return 0
  to="$ROOT.edited/$(date +%Y-%m-%d_%H-%M-%S)"
  # Not over what was kept before: this computer's clock may go back.
  while [ -e "$to" ]; do to+=+; done
  mkdir -p "$to"
  xargs --delimiter='\n' cp --parents --target-directory="$to" <<<"$files"
  echo "what was changed here since the last deploy is in $to:"
  echo "  ${files//$'\n'/$'\n'  }"
}

# deploy.sh has stopped the stack. Called here it may still run, and be in the water.
idle() {
  ! grep -aqs -- "$ROOT/install/lib/" /proc/[0-9]*/cmdline ||
    die "a stack or a build runs here, and nothing was changed: pixi run -e jetson stop"
}

look() {
  echo "version $(version)"
  echo "pixi $(pixi --version | cut -d ' ' -f 2)"
  if [ -e $UNFINISHED ]; then
    # Its environment is still that of the version before, and nobody edited half a deploy.
    echo "lock $PREVIOUS/pixi.lock"
    return
  fi
  echo "lock $ROOT/pixi.lock"
  if deployed; then
    echo "by $(cat $DEPLOYED/by)"
    echo "commit $(cat $DEPLOYED/commit)"
    # By git's checksums, for a laptop to tell whether it has them in any commit
    if [ -e $DEPLOYED/missions_by ]; then
      echo "missions_by $(cat $DEPLOYED/missions_by)"
      synced_trees | cut -c 67- | while IFS= read -r file; do echo "tree $(git hash-object "$file")  $file"; done
    fi
  else
    echo "commit $(git rev-parse HEAD 2>/dev/null || true)"
  fi
  edited | sed 's/^/edited /'
}

# The whole tree. Times count to the nanosecond, not the second in which another file may have been written.
copy() { rsync --archive --delete --modify-window=-1 "${KEEP_OUT[@]}" "$@"; }

keep() {
  local free size
  idle
  free=$(df --output=avail -BM . | tail -n 1 | tr -dc 0-9)
  size=$(du -sm "${KEEP_OUT[@]//=\//=./}" . | cut -f 1)
  # The copy, and what a build adds
  [ "$free" -gt $((size + 500)) ] || die "only $free MB free here, for a copy of $size: pixi run -e jetson bags prune"
  if [ -e $UNFINISHED ]; then
    echo "the last deploy did not finish: a rollback still goes to what was there before it"
  else
    echo "keeping $(version) for a rollback"
    save_edited
    # The version last: a copy without one was cut off.
    rm -f "$PREVIOUS/$DEPLOYED/version"
    copy --exclude=/$DEPLOYED/version ./ "$PREVIOUS/"
    mkdir -p "$PREVIOUS/$DEPLOYED"
    version >"$PREVIOUS/$DEPLOYED/version"
  fi
  mkdir -p $DEPLOYED
  touch $UNFINISHED
  # With a clock that went back, what is copied next would look older than what was built from it before, and make would
  # leave it out. So nothing built is newer than now.
  find build install -type f -newermt "@$(date +%s)" -exec touch {} + 2>/dev/null || true
}

environment() {
  # Without the network, as on competition day: what is missing has to show here.
  export PIXI_OFFLINE=true
  local packages="$ROOT/.cache/jetson"
  if [ -d "$packages" ] && PIXI_CACHE_DIR="$packages" pixi install --frozen -e jetson; then
    return
  fi
  pixi install --frozen -e jetson
}

finish() {
  sync # all of it before this says so: the battery may be unplugged next
  rm -f $UNFINISHED
  sync
}

build() {
  environment
  pixi run --frozen -e jetson build
  git rev-parse HEAD >$DEPLOYED/head 2>/dev/null || true
  sources >$DEPLOYED/files
  rm -f $DEPLOYED/missions_by $DEPLOYED/trees
  finish
}

rollback() {
  [ -e "$PREVIOUS/$DEPLOYED/version" ] || die "there is no $PREVIOUS, or only a part of it: nothing was changed"
  idle
  echo "going back from $(version) to $(cat "$PREVIOUS/$DEPLOYED/version")"
  [ -e $UNFINISHED ] || save_edited
  mkdir -p $DEPLOYED
  touch $UNFINISHED
  # protect: as in deploy.sh, what else came to lie here since is not deleted.
  copy --exclude=/$UNFINISHED --filter='protect /*' --filter='protect /weights/*' "$PREVIOUS/" ./
  environment
  finish
  echo "back to $(version)"
}

synced() { # WHO
  deployed || return 0
  local version
  # As the last deploy had them
  [ -e $DEPLOYED/trees ] || grep "$TREES" $DEPLOYED/files >$DEPLOYED/trees || true
  echo "$1" >$DEPLOYED/missions_by
  {
    grep -v "$TREES" $DEPLOYED/files
    sources | grep "$TREES"
  } | LC_ALL=C sort >$DEPLOYED/files.new
  mv $DEPLOYED/files.new $DEPLOYED/files
  version=$(cat $DEPLOYED/version)
  echo "${version%+missions.*}+missions.$(grep "$TREES" $DEPLOYED/files | sha256sum | cut -c 1-6)" >$DEPLOYED/version
}

clean() {
  idle
  # What was deployed is still known, too.
  find build install log -mindepth 1 -maxdepth 1 ! -name spinnaker_camera_driver ! -name deployed -exec rm -rf {} + || true
}

case ${1:-} in
look | keep | build | rollback | clean) "$1" ;;
synced) synced "${2:?whose sync-mission?}" ;;
-h | --help) usage ;;
*)
  usage >&2
  exit 2
  ;;
esac
