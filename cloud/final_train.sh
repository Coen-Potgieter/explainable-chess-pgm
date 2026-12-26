#!/usr/bin/env bash
# (Run on the VM as uploaded on 2026-12-25, with this repo's b_search.py copied to scripts/b_search_final.py so the
# running full-width job kept its own copy.)
# On the VM (design §3.14, full training split): wait for depth 5, pause the full-width service
# (depth 6 resumes from its saved chunks afterwards), search the whole training split at depths 1-3
# with candidates, then restart the service. Log: data/v3/final_train.log
cd ~/ecp
LOG=data/v3/final_train.log
echo "=== waiting for d5ab $(date -u +%FT%TZ)" >> $LOG
until [ -f data/v3/search/B_d5ab_rs.npz ]; do sleep 120; done
sleep 90
echo "=== d5ab done; pausing the full-width service $(date -u +%FT%TZ)" >> $LOG
sudo systemctl stop ecp-search.service
.venv/bin/python scripts/b_search.py --engine rust --workers 0 --isolate --chunk 1000 --verify 5 \
  --ids data/v3/final/ids_train_full.parquet --root data/v3/processed --tag _trainfull \
  --modes d1_rd6c_fv12 d2_rd6c_fv12 d3_rd6c_fv12 >> $LOG 2>&1
echo "=== train search exit $? $(date -u +%FT%TZ); restarting the full-width service" >> $LOG
sudo systemctl start ecp-search.service
