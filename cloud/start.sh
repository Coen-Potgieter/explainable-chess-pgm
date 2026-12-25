#!/usr/bin/env bash
# Run locally: create the VM, copy the code and data bundle, set it up, and start the runs as a
# systemd service (restarts after a crash or reboot and resumes from saved chunks).
# Usage: bash cloud/start.sh [machine type]   (default t2a-standard-32)
# Settings: VM, ZONE, MODES, CHUNK, FIRST_LIMIT (environment); NO_SERVICE=1 only sets up (tests).
set -euo pipefail
cd "$(dirname "$0")/.."
VM=${VM:-ecp-search}
ZONE=${ZONE:-us-central1-a}
TYPE=${1:-t2a-standard-32}
MODES=${MODES:-"d3ab d4ab d5ab d6ab"}
CHUNK=${CHUNK:-50}
FIRST_LIMIT=${FIRST_LIMIT:-21600}
case $TYPE in
  c4a-*) DISK=hyperdisk-balanced ;;
  *) DISK=pd-balanced ;;
esac

BUNDLE=$(mktemp -d)/ecp_bundle.tgz
COPYFILE_DISABLE=1 tar czf "$BUNDLE" --exclude target --exclude __pycache__ \
  src scripts/b_search.py rust/ecp_core cloud \
  data/processed/engine/evals.parquet data/v3/old/processed/positions data/v3/fits/r2f_v3f_six.npz
echo "bundle: $(du -h "$BUNDLE" | cut -f1)"

if ! gcloud compute instances describe "$VM" --zone "$ZONE" >/dev/null 2>&1; then
  gcloud compute instances create "$VM" --zone "$ZONE" --machine-type "$TYPE" \
    --image-family ubuntu-2404-lts-arm64 --image-project ubuntu-os-cloud \
    --boot-disk-size 30GB --boot-disk-type "$DISK" --maintenance-policy MIGRATE \
    --labels purpose=ecp-search
  for i in $(seq 30); do
    gcloud compute ssh "$VM" --zone "$ZONE" --command true -- -o ConnectTimeout=10 >/dev/null 2>&1 && break
    sleep 10
  done
fi
gcloud compute scp --zone "$ZONE" "$BUNDLE" "$VM":~/ecp_bundle.tgz
gcloud compute ssh "$VM" --zone "$ZONE" --command "set -eo pipefail
  mkdir -p ~/ecp && cd ~/ecp && tar xzf ~/ecp_bundle.tgz
  bash cloud/setup_vm.sh 2>&1 | tail -3
  [ "${NO_SERVICE:-0}" = 1 ] && exit 0
  printf 'MODES=\"%s\"\nCHUNK=%s\nFIRST_LIMIT=%s\n' '$MODES' '$CHUNK' '$FIRST_LIMIT' > cloud/run.env
  cat cloud/run.env
  rm -rf data/v3/search/*_first* data/v3/search/chunks/*_first* time_cloud.py time_cloud.log
  sudo tee /etc/systemd/system/ecp-search.service >/dev/null <<UNIT
[Unit]
Description=ECP full-width search (docs/design.md 3.12)
After=network-online.target
StartLimitIntervalSec=86400
StartLimitBurst=5

[Service]
User=\$USER
WorkingDirectory=\$HOME/ecp
EnvironmentFile=\$HOME/ecp/cloud/run.env
ExecStart=/bin/bash \$HOME/ecp/cloud/run_all.sh
Restart=on-failure
RestartSec=60

[Install]
WantedBy=multi-user.target
UNIT
  sudo systemctl daemon-reload
  sudo systemctl enable --now ecp-search.service
  sleep 5; systemctl is-active ecp-search.service"
[ "${NO_SERVICE:-0}" = 1 ] && { echo "set up $VM ($TYPE), service not started"; exit 0; }
echo "started on $VM ($TYPE, $ZONE). Progress: bash cloud/status.sh"
