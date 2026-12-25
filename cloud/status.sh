#!/usr/bin/env bash
# Run locally: is the VM running, and how far is each mode? Prints the VM state, the service
# state, finished modes, and the latest progress lines with a rough time left.
# Usage: bash cloud/status.sh
VM=${VM:-ecp-search}
ZONE=${ZONE:-us-central1-a}
STATE=$(gcloud compute instances describe "$VM" --zone "$ZONE" --format="value(status)" 2>/dev/null)
echo "VM $VM: ${STATE:-not found}"
if [ "$STATE" != "RUNNING" ]; then
  [ "$STATE" = "TERMINATED" ] && echo "(stopped: either all runs finished and it powered off, or it was stopped; results are on its disk)"
  exit 0
fi
gcloud compute ssh "$VM" --zone "$ZONE" --command '
  cd ~/ecp
  echo "service: $(systemctl is-active ecp-search.service)"
  ls data/v3/search/B_*ab_rs.npz 2>/dev/null | sed "s|.*/B_|finished: |; s|_rs.npz||"
  [ -f data/v3/cloud_done ] && echo "ALL DONE"
  grep -E "^=== |retrying|exit code|verify|FAILED|Error" data/v3/cloud_run.log | tail -6
  last=$(grep -E ": [0-9,]+/[0-9,]+ \([0-9]+s\)" data/v3/cloud_run.log | tail -1)
  echo "latest: $last"
  echo "$last" | python3 -c "
import re, sys
m = re.search(r\"([0-9,]+)/([0-9,]+) \\((\\d+)s\\)\", sys.stdin.read())
if m:
    d, n, s = int(m[1].replace(\",\", \"\")), int(m[2].replace(\",\", \"\")), int(m[3])
    left = s / d * (n - d) if d else 0
    print(f\"{d / n:.0%} of this mode; about {left / 3600:.1f} h left for it (from the average so far)\")
"' 2>/dev/null
