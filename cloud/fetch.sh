#!/usr/bin/env bash
# Run locally: copy the finished outputs and the log from the VM into data/v3/ (starting the VM
# first if it powered off). Does not delete the VM; do that after checking the files:
#   gcloud compute instances delete ecp-search --zone us-central1-a
# Usage: bash cloud/fetch.sh
set -euo pipefail
cd "$(dirname "$0")/.."
VM=${VM:-ecp-search}
ZONE=${ZONE:-us-central1-a}
if [ "$(gcloud compute instances describe "$VM" --zone "$ZONE" --format="value(status)")" != "RUNNING" ]; then
  gcloud compute instances start "$VM" --zone "$ZONE"
  sleep 30  # after finishing, run_all.sh sees data/v3/cloud_done and leaves the VM up
fi
mkdir -p data/v3/search data/v3/cloud
gcloud compute scp --zone "$ZONE" "$VM:~/ecp/data/v3/cloud_run.log" data/v3/cloud/
gcloud compute ssh "$VM" --zone "$ZONE" --command "ls ~/ecp/data/v3/search/B_*_rs*.npz" | while read -r f; do
  gcloud compute scp --zone "$ZONE" "$VM:$f" data/v3/cloud/
done
ls -la data/v3/cloud/
