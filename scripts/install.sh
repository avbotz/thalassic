#!/usr/bin/env bash
# Sets up a fresh machine: pixi, submodules, environment, git hooks, build, model weights.

set -euo pipefail

if [ $# -gt 0 ]; then
  cat <<'EOF'
usage: install.sh

Sets up this checkout: installs pixi to ~/.pixi/bin if it is missing, fetches the submodules, installs
the environment (jetson on a Jetson, else default) and the git hooks, builds, and downloads the model
weights. Needs the internet and several GB; no root. Safe to run again.
EOF
  [[ $1 == -h || $1 == --help ]]
  exit
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if ! command -v pixi >/dev/null 2>&1; then
  if [ ! -x "$HOME/.pixi/bin/pixi" ]; then
    echo "==> Installing pixi to ~/.pixi/bin"
    curl -fsSL https://pixi.sh/install.sh | sh
  fi
  export PATH="$HOME/.pixi/bin:$PATH"
fi

env=default
if [ -e /etc/nv_tegra_release ]; then
  env=jetson
fi

echo "Fetching submodules"
git submodule update --init --recursive

echo "Creating the pixi environment '$env' from pixi.lock"
pixi install --frozen -e "$env"

# The hooks run in the default environment, which the Jetson does not have.
if [ "$env" = default ]; then
  echo "Installing the git hooks"
  pixi run --frozen pre-commit install
fi

echo "Building the workspace"
pixi run --frozen -e "$env" build

echo "Downloading the model weights"
pixi run --frozen -e "$env" fetch-weights

echo "Done: environment '$env' is installed and built"
if [ "$env" = jetson ]; then
  echo "Next, once: sudo deploy/jetson/setup.sh"
fi
