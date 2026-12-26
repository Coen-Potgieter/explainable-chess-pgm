#!/usr/bin/env bash
# Elo games on the VM (docs/design.md §3.15). Pauses the full-width service, plays, restarts it.
# Started as: sudo systemd-run --unit ecp-elo --uid $USER bash ~/ecp/cloud/elo_run.sh
set -o pipefail
cd ~/ecp
LOG=~/ecp/data/v3/elo.log
export PATH=$HOME/bin:$PATH MORLOCK_BIN=$HOME/bin
trap 'echo "=== elo exit $? $(date -u +%FT%TZ); restarting the full-width service" >> $LOG; sudo systemctl start ecp-search.service' EXIT
echo "=== elo start $(date -u +%FT%TZ); pausing the full-width service" >> $LOG
sudo systemctl stop ecp-search.service
[ -f data/v3/final/pop_index.npz ] || .venv/bin/python scripts/play_final.py pop-index >> $LOG 2>&1
.venv/bin/python scripts/play_final.py play --workers 30 >> $LOG 2>&1
