#!/usr/bin/env bash
# The full-width runs (docs/design.md §3.12), one mode after another, resumable. A finished mode
# (its output file exists) is skipped; an unfinished one resumes from its saved chunks. When every
# mode is done the VM powers off, so it stops using credit (the disk, with the results, is kept).
# Started by the systemd unit installed by cloud/start.sh; progress in data/v3/cloud_run.log.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=data/v3/cloud_run.log
MODES=${MODES:-"d3ab d4ab d5ab d6ab"}
CHUNK=${CHUNK:-50}
FIRST_LIMIT=${FIRST_LIMIT:-21600}
mkdir -p data/v3/search
if [ -f data/v3/cloud_done ]; then  # restarted after finishing (e.g. to fetch results): stay up, do nothing
  echo "=== already finished; not powering off ($(date -u +%FT%TZ))" >> "$LOG"
  exit 0
fi
echo "=== start $(date -u +%FT%TZ), modes: $MODES, $(nproc) cpus" >> "$LOG"
for m in $MODES; do
  if [ -f "data/v3/search/B_${m}_rs.npz" ]; then
    echo "$m: already done" >> "$LOG"
    continue
  fi
  echo "=== $m start $(date -u +%FT%TZ)" >> "$LOG"
  if ! .venv/bin/python scripts/b_search.py --engine rust --workers 0 --isolate --chunk "$CHUNK" \
      --verify 5 --first-limit "$FIRST_LIMIT" --modes "$m" >> "$LOG" 2>&1; then
    echo "=== $m FAILED $(date -u +%FT%TZ)" >> "$LOG"
    exit 1
  fi
  echo "=== $m done $(date -u +%FT%TZ)" >> "$LOG"
done
echo "=== ALL DONE $(date -u +%FT%TZ)" >> "$LOG"
touch data/v3/cloud_done
sudo shutdown -h +2
