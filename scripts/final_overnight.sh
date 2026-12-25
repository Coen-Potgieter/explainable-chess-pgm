#!/usr/bin/env bash
# Freeze and final test evaluation, end to end (docs/design.md §3.14). DRY=1: the pipeline test
# on ids_dry.parquet (no test positions). Log: data/v3/final/run{_dry}.log
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${DRY:-0}" = 1 ]; then IDS=data/v3/final/ids_dry.parquet; TAG=_dry; FLAG=--dry; else IDS=data/v3/final/ids.parquet; TAG=_final; FLAG=; fi
PY=.venv/bin/python
echo "=== search $(date)"
$PY scripts/b_search.py --engine rust --workers 0 --isolate --chunk 200 --verify 5 --ids "$IDS" --tag "$TAG" \
  --modes d1_rd6c_fv12 d2_rd6c_fv12 d3_rd6c_fv12
echo "=== maia $(date)"
$PY scripts/run_maia.py predict --data v3 --ids "$IDS"
echo "=== fit and score $(date)"
$PY scripts/final_eval.py run $FLAG --tag "$TAG"
echo "=== done $(date)"
