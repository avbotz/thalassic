#!/usr/bin/env bash
# Vehicle OS configuration for the Jetson AGX Orin: installs deploy/jetson/files and deploy/udev.

set -euo pipefail

usage() {
  cat <<'USAGE'
usage: sudo deploy/jetson/setup.sh      as the vehicle's user, from a checkout of theirs

Installs what is in deploy/jetson/files and deploy/udev, and the few packages those need, then checks the
result and names what is missing. Safe to run again, and needed after a change to either folder. Only the
packages need the internet, the first time. It ends the network connections of end0, so not over SSH if
the address changes. Reboot afterwards.

It installs thalassic.service, which starts the stack, and does not enable it. To start the stack at boot:
sudo systemctl enable thalassic
USAGE
}

case ${1:-} in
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

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
FILES="$REPO_ROOT/deploy/jetson/files"
ETC="${SETUP_ROOT:-}/etc" # the tests install to another root
SBIN="${SETUP_ROOT:-}/usr/local/sbin"

step() { echo "==> $*"; }
die() {
  echo " ! $*" >&2
  exit 1
}
put() { # MODE FILE FOLDER [NAME]
  install -D -m "$1" "$FILES/$2" "$3/${4:-$2}"
}

[ "$(id -u)" -eq 0 ] || die "run with sudo"
[ -e "$ETC/nv_tegra_release" ] || die "not a Jetson (no /etc/nv_tegra_release)"
# Under sudo $USER is root, who needs none of this.
user=${SUDO_USER:-}
if [ -z "$user" ] || [ "$user" = root ]; then
  die "run it with sudo from the vehicle's user, not as root: that user runs the stack"
fi
if "$REPO_ROOT/scripts/stack.sh" status >/dev/null; then
  die "a stack is running, and this takes the network and the devices from under it: pixi run -e jetson stop"
fi
trap 'echo " ! failed during the step above; fix the error and rerun" >&2' ERR

step "Packages"
# chrony: time for the DVL and the camera. v4l-utils: the front camera's udev rule sets its focus with it. rsync:
# deploy.sh and the bags. git, lsb-release: the build.
missing=()
for package in chrony v4l-utils rsync git lsb-release; do
  state=$(dpkg-query --show --showformat='${db:Status-Status}' "$package" 2>/dev/null || true)
  [ "$state" = installed ] || missing+=("$package")
done
if [ ${#missing[@]} -gt 0 ]; then
  apt-get update
  apt-get install -y "${missing[@]}"
fi

step "Groups for $user"
# dialout: serial devices, video and render: cameras and GPU, systemd-journal: the stack's log
for group in dialout video render systemd-journal; do
  if getent group "$group" >/dev/null; then
    usermod -aG "$group" "$user"
  fi
done

step "Nothing takes the serial ports, or the processor in the middle of a run"
# ModemManager tries new serial ports for modems, brltty takes FTDI cables such as the IMU's for braille displays, apt
# upgrades what it finds as soon as the router has internet, at the first boot of the day (upgrade by hand), and a
# desktop without a user may put the computer to sleep.
for unit in ModemManager.service brltty.service brltty-udev.service \
  apt-daily.timer apt-daily-upgrade.timer unattended-upgrades.service \
  sleep.target suspend.target hibernate.target hybrid-sleep.target; do
  if systemctl mask "$unit"; then
    systemctl stop "$unit" 2>/dev/null || true # not all are there
  fi
done

step "udev rules"
install -D -m 0644 -t "$ETC/udev/rules.d" "$REPO_ROOT"/deploy/udev/*.rules
udevadm control --reload-rules
udevadm trigger

step "Socket buffers (GigE down camera)"
put 0644 60-thalassic-gige.conf "$ETC/sysctl.d"
sysctl --system >/dev/null

step "pixi installs pixi.lock as it is"
# Else a pixi.toml that was not locked again has `pixi run` look for packages, which takes the internet.
grep -qx PIXI_FROZEN=true "$ETC/environment" 2>/dev/null || echo PIXI_FROZEN=true >>"$ETC/environment"

step "Time: NTP server, and no steps once the stack may run"
put 0644 thalassic-ntp.conf "$ETC/chrony/conf.d" thalassic.conf
# Ubuntu's own file comes after conf.d and would allow steps again.
sed -i 's/^makestep/# thalassic.conf has it: &/' "$ETC/chrony/chrony.conf"
put 0755 thalassic-clock "$SBIN"
for unit in thalassic-clock.service thalassic-clock-save.service thalassic-clock-save.timer; do
  put 0644 "$unit" "$ETC/systemd/system"
done
systemctl enable chrony
systemctl restart chrony

step "Shared memory and log"
put 0644 thalassic-logind.conf "$ETC/systemd/logind.conf.d" thalassic.conf
put 0644 thalassic-journald.conf "$ETC/systemd/journald.conf.d" thalassic.conf
systemctl reload systemd-logind
systemctl restart systemd-journald

step "Power mode, fan and GPU"
systemctl disable --now nvfancontrol.service
put 0755 thalassic-fan-max "$SBIN"
for unit in thalassic-power-mode thalassic-fan thalassic-gpu-firmware; do
  put 0644 "$unit.service" "$ETC/systemd/system"
done

step "The stack as a service, for $user in $REPO_ROOT"
unit="$ETC/systemd/system/thalassic.service"
put 0644 thalassic.service "$ETC/systemd/system"
sed -i "s|^User=avbotz$|User=$user|; s|/home/avbotz/thalassic|$REPO_ROOT|g" "$unit"
put 0644 thalassic-polkit.rules "$ETC/polkit-1/rules.d" 50-thalassic.rules
sed -i "s|\"avbotz\"|\"$user\"|" "$ETC/polkit-1/rules.d/50-thalassic.rules"

systemctl daemon-reload
systemctl enable thalassic-power-mode.service thalassic-fan.service thalassic-gpu-firmware.service \
  thalassic-clock.service thalassic-clock-save.timer
systemctl restart thalassic-power-mode.service thalassic-fan.service thalassic-clock-save.timer

step "Static address and name servers"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/etc"
cp -a "$ETC/netplan" "$stage/etc/"
put 0600 60-thalassic-vehicle.yaml "$stage/etc/netplan"
netplan generate --root-dir "$stage" || die "netplan rejected 60-thalassic-vehicle.yaml (error above); the network is as it was"
put 0600 60-thalassic-vehicle.yaml "$ETC/netplan" # 0600 or netplan warns
netplan apply

step "Checking"
trap - ERR
problems=0
check() { # WHAT IS WRONG IF COMMAND FAILS, COMMAND ...
  local wrong=$1
  shift
  if ! "$@" >/dev/null 2>&1; then
    echo " ! $wrong"
    problems=$((problems + 1))
  fi
}
contains() { grep -qF -- "$1" <<<"$("${@:2}" 2>/dev/null)"; } # TEXT COMMAND ...
steps() { cat "$ETC/chrony/chrony.conf" "$ETC"/chrony/conf.d/*.conf | grep '^makestep' | sort -u; }

for group in dialout video; do
  check "$user is not in the group $group: the drivers cannot open their devices" contains " $group " echo " $(id -nG "$user") "
done
check "no v4l2-ctl: the front camera's rule cannot set it" command -v v4l2-ctl
check "chrony does not run: the DVL and the down camera get no time" systemctl is-active chrony
check "something allows chrony to step the clock: $(steps | tr '\n' ' ')" [ "$(steps)" = "makestep 1 0" ]
check "the clock is not set at boot" systemctl is-enabled thalassic-clock.service
check "the GPU's firmware path is not set at boot" systemctl is-enabled thalassic-gpu-firmware.service
check "the fan service failed: systemctl status thalassic-fan" systemctl is-active thalassic-fan.service
check "the power mode is not MAXN: a reboot may be needed for it (nvpmodel -q)" contains MAXN nvpmodel -q
check "thalassic.service does not start $REPO_ROOT/scripts/stack.sh" grep -qxF "ExecStart=$REPO_ROOT/scripts/stack.sh run" "$unit"
check "logind still deletes the stack's shared memory: reboot" contains "b false" busctl get-property \
  org.freedesktop.login1 /org/freedesktop/login1 org.freedesktop.login1.Manager RemoveIPC
address=$(sed -nE 's|^ *- ([0-9.]+/[0-9]+) *$|\1|p' "$FILES/60-thalassic-vehicle.yaml")
address_there() {
  local _
  for _ in {1..10}; do # it takes netplan a moment
    ! contains " $address " ip -4 -oneline address show dev end0 || return 0
    sleep 0.5
  done
  return 1
}
check "end0 does not have the address $address" address_there

absent=()
for device in maritime naviguider_imu front_camera; do
  link="${SETUP_ROOT:-}/dev/$device"
  if [ -e "$link" ]; then
    # Another FT232 or webcam may have got the name.
    echo "  /dev/$device is $(readlink -f "$link"): $(udevadm info --query=property --property=ID_SERIAL --value "$link")"
  else
    absent+=("/dev/$device")
  fi
done
if [ ${#absent[@]} -gt 0 ]; then
  echo " ! not there: ${absent[*]}. Plugged in? If so, its rule in deploy/udev does not match: udevadm info"
fi
if ! compgen -G "${SETUP_ROOT:-}/sys/class/devfreq/*gpu*" >/dev/null; then
  echo " ! the GPU did not start at this boot; it will after a reboot"
fi

echo
if [ "$problems" -gt 0 ]; then
  echo "Not done: $problems problems above."
  exit 1
fi
cat <<DONE
Done. Reboot now: the groups and the GPU's firmware path apply after it.
The stack starts by hand (pixi run -e jetson start) or, once you enable it, at boot:
  sudo systemctl enable thalassic
DONE
