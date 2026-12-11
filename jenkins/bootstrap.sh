#!/usr/bin/env bash
# ONE-TIME Part-I setup, run on the VM from the repo root:
#   export KAGGLE_USERNAME=... KAGGLE_KEY=... DOCKER_USER=... DOCKER_TOKEN=...
#   bash jenkins/bootstrap.sh
# Creates the two private Kaggle datasets, runs the first full training on T4 x2,
# creates the checkpoint, builds + pushes the Docker image (:latest and :build-0) and starts the app.
set -euo pipefail
# new-style Kaggle tokens (KGAT_...) go in KAGGLE_API_TOKEN; legacy keys stay in KAGGLE_KEY
[[ "${KAGGLE_KEY:-}" == KGAT_* ]] && export KAGGLE_API_TOKEN="$KAGGLE_KEY" && unset KAGGLE_KEY
ROLL=fa23-bcs-141
DATA_DS="$KAGGLE_USERNAME/$ROLL-batches"; CKPT_DS="$KAGGLE_USERNAME/$ROLL-checkpoint"
KERNEL="$KAGGLE_USERNAME/$ROLL-train";    IMAGE="$DOCKER_USER/$ROLL-food101"
ls config/*.json >/dev/null || { echo "Put your emailed config/<roll>.json in config/ first"; exit 1; }
grep -q YOUR_KAGGLE_USERNAME kaggle/kernel-metadata.json && sed -i "s/YOUR_KAGGLE_USERNAME/$KAGGLE_USERNAME/g" kaggle/kernel-metadata.json

meta() { printf '{"title":"%s","id":"%s","licenses":[{"name":"CC0-1.0"}]}\n' "${2#*/}" "$2" > "$1/dataset-metadata.json"; }
wait_ready() { sleep 20; until [[ "$(kaggle datasets status "$1" 2>&1 | tail -n1)" == *ready* ]]; do echo "waiting for $1"; sleep 10; done; }

D=$(mktemp -d); cp split.py config/*.json "$D/"; echo none > "$D/current_batch.txt"; meta "$D" "$DATA_DS"
kaggle datasets create -p "$D" || kaggle datasets version -p "$D" -m "initial"
C=$(mktemp -d); echo "Checkpoint of the deployed model ($ROLL)." > "$C/CHECKPOINT.md"; meta "$C" "$CKPT_DS"
kaggle datasets create -p "$C" || kaggle datasets version -p "$C" -m "reset: first full training"
wait_ready "$DATA_DS"; wait_ready "$CKPT_DS"

kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4; sleep 30
while true; do
  S=$(kaggle kernels status "$KERNEL" 2>&1 || true); echo "$(date +%T) $S"
  case "${S,,}" in *complete*) break ;; *error*|*cancel*) echo "Kaggle run failed - open the kernel log on kaggle.com"; exit 1 ;; esac
  sleep 60
done

OUT=$(mktemp -d); kaggle kernels output "$KERNEL" -p "$OUT" -o
cp "$OUT/model.pt" "$OUT/metrics.json" "$OUT/train.txt" "$OUT/test.txt" .; cat metrics.json
cp model.pt metrics.json "$C/"; kaggle datasets version -p "$C" -m "build-0 first full training"

echo "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
docker build -t "$IMAGE:latest" -t "$IMAGE:build-0" .
docker push "$IMAGE:build-0"; docker push "$IMAGE:latest"
docker rm -f food101 2>/dev/null || true
docker run -d --name food101 --restart always -p 8000:8000 "$IMAGE:latest"
sleep 20; curl -s localhost:8000/accuracy; echo; echo "Part-I deployed"
