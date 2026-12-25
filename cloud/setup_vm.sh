#!/usr/bin/env bash
# One-time setup on the cloud VM (docs/design.md §3.12): system packages, Rust, a Python venv with
# the four packages b_search.py needs (same versions as the local machine), and the Rust core.
# Run from the unpacked bundle: bash cloud/setup_vm.sh
set -euo pipefail
cd "$(dirname "$0")/.."

sudo apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q build-essential python3.12-venv python3.12-dev curl
if ! command -v cargo >/dev/null && [ ! -x "$HOME/.cargo/bin/cargo" ]; then
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.87.0
fi
source "$HOME/.cargo/env"
python3.12 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q numpy==2.5.5 pandas==3.1.2 pyarrow==26.0.1 chess==2.0.0 maturin==1.17.0
(cd rust/ecp_core && VIRTUAL_ENV=../../.venv ../../.venv/bin/maturin develop --release -q)
.venv/bin/python -c "import ecp_core; print('ecp_core ok', len(ecp_core.PHI), 'features')"
echo "SETUP DONE"
