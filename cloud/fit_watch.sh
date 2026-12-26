#!/usr/bin/env bash
# On the VM: after the training-split search, pause the full-width service, fit the final model's
# B arm on the whole training split (both variants), then restart the service.
# Log: ~/ecp/data/v3/fit_full.log
cd ~/ecpfit
LOG=~/ecp/data/v3/fit_full.log
echo "=== waiting for the training-split search $(date -u +%FT%TZ)" >> $LOG
until grep -q "train search exit" ~/ecp/data/v3/final_train.log 2>/dev/null; do sleep 120; done
sleep 30
echo "=== pausing the full-width service for the fit $(date -u +%FT%TZ)" >> $LOG
sudo systemctl stop ecp-search.service
.venv/bin/python scripts/fit_final_full.py >> $LOG 2>&1
echo "=== fit exit $? $(date -u +%FT%TZ); restarting the full-width service" >> $LOG
sudo systemctl start ecp-search.service
