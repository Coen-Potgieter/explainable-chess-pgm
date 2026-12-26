#!/usr/bin/env bash
# One-off VM setup for the Elo games (docs/design.md §3.15): lc0 0.32.1 (Maia, blas backend) and
# herohde's morlock engines (sargon, bernstein, turochamp) in ~/bin. Run on the VM.
set -eo pipefail
sudo apt-get update -qq
sudo apt-get install -y -qq meson ninja-build libopenblas-dev zlib1g-dev git build-essential
mkdir -p ~/bin ~/src
if [ ! -x ~/bin/lc0 ]; then
  cd ~/src && rm -rf lc0 && git clone -q --depth 1 -b v0.32.1 --recurse-submodules https://github.com/LeelaChessZero/lc0.git
  cd lc0 && ./build.sh release -Dblas=true -Dopenblas=true > ~/src/lc0_build.log 2>&1
  cp build/release/lc0 ~/bin/lc0
fi
if [ ! -x ~/go/bin/go ]; then
  cd ~ && curl -sSL https://go.dev/dl/go1.24.2.linux-arm64.tar.gz -o go.tgz && tar xzf go.tgz && rm go.tgz
fi
cd ~/src && rm -rf morlock && git clone -q https://github.com/herohde/morlock.git && cd morlock
git rev-parse HEAD > ~/bin/morlock.commit
for e in sargon bernstein turochamp; do ~/go/bin/go build -o ~/bin/$e ./cmd/$e; done
~/bin/lc0 --help | head -2
echo "morlock $(cat ~/bin/morlock.commit)"
echo "ELO SETUP DONE"
