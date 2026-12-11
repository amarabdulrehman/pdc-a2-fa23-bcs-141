#!/usr/bin/env bash
# Jenkins Freestyle "Execute shell" step:   bash jenkins/build.sh
# Secrets come from Jenkins Credentials (bindings): KAGGLE_USERNAME, KAGGLE_KEY, DOCKER_USER, DOCKER_TOKEN
set -euo pipefail
# new-style Kaggle tokens (KGAT_...) go in KAGGLE_API_TOKEN; legacy keys stay in KAGGLE_KEY
[[ "${KAGGLE_KEY:-}" == KGAT_* ]] && export KAGGLE_API_TOKEN="$KAGGLE_KEY" && unset KAGGLE_KEY

ROLL=fa23-bcs-141
DATA_DS="$KAGGLE_USERNAME/$ROLL-batches"
CKPT_DS="$KAGGLE_USERNAME/$ROLL-checkpoint"
KERNEL="$KAGGLE_USERNAME/$ROLL-train"
IMAGE="$DOCKER_USER/$ROLL-food101"
APP_URL="${APP_URL:-http://localhost:8000}"
PORT=8000
BUILD_NUMBER="${BUILD_NUMBER:-0}"

wait_dataset() {  # poll "kaggle datasets status" until ready (max 15 min)
  sleep 20
  for _ in $(seq 1 90); do
    s=$(kaggle datasets status "$1" 2>&1 | tail -n1 || true); echo "dataset $1: $s"
    [[ "${s,,}" == *ready* ]] && return 0
    [[ "${s,,}" == *error* ]] && { echo "dataset processing failed"; exit 1; }
    sleep 10
  done
  echo "dataset $1 not ready after 15 min"; exit 1
}

# ---------- (1) find the batch file added/changed by the latest commit ----------
BATCH=$(git diff --name-only HEAD~1 HEAD -- data/ 2>/dev/null | grep -E '\.csv$' | while read -r f; do [ -f "$f" ] && echo "$f"; done | tail -n1 || true)
if [ -z "$BATCH" ]; then
  echo "No new batch file in data/ in the latest commit - nothing to do."
  exit 0
fi
NAME=$(basename "$BATCH" .csv)
echo "New batch: $BATCH -> $NAME ($(($(wc -l < "$BATCH") - 1)) rows)"

STAGE=$(mktemp -d)
cp "$BATCH" split.py config/*.json "$STAGE/"
echo "$NAME" > "$STAGE/current_batch.txt"
printf '{"title":"%s-batches","id":"%s","licenses":[{"name":"CC0-1.0"}]}\n' "$ROLL" "$DATA_DS" > "$STAGE/dataset-metadata.json"
kaggle datasets version -p "$STAGE" -m "$NAME (jenkins build $BUILD_NUMBER)"
wait_dataset "$DATA_DS"

# ---------- (2) start retraining on Kaggle, GPU T4 x2 ----------
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4
sleep 30

# ---------- (3) poll until finished (40 min timeout) ----------
START=$(date +%s)
while true; do
  S=$(kaggle kernels status "$KERNEL" 2>&1 || true); echo "$(date +%T) $S"
  case "${S,,}" in
    *complete*) break ;;
    *error*|*cancel*) echo "Kaggle run failed"; kaggle kernels output "$KERNEL" -p /tmp/kfail >/dev/null 2>&1 || true
                      tail -n 40 /tmp/kfail/*.log 2>/dev/null || true; exit 1 ;;
  esac
  if [ $(( $(date +%s) - START )) -gt 2400 ]; then echo "Timeout: Kaggle run took more than 40 minutes"; exit 1; fi
  sleep 30
done

# ---------- (4) download model.pt and metrics.json ----------
OUT=$(mktemp -d)
kaggle kernels output "$KERNEL" -p "$OUT" -o
test -f "$OUT/model.pt" && test -f "$OUT/metrics.json"
grep -h "GPUs available\|TEST top-1\|epoch " "$OUT"/*.log 2>/dev/null | tail -n 12 || true

# ---------- gate ----------
NEW=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['accuracy'])" "$OUT/metrics.json")
CUR=$(curl -s --max-time 15 "$APP_URL/accuracy" | python3 -c "import json,sys;print(float(json.load(sys.stdin)['accuracy']))" 2>/dev/null || echo 0)
echo "new model accuracy = $NEW | running app accuracy = $CUR"

if python3 -c "import sys;sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" "$NEW" "$CUR"; then
  python3 - "$OUT/metrics.json" "build-$BUILD_NUMBER" <<'PY'
import json, sys
m = json.load(open(sys.argv[1])); m["model_version"] = sys.argv[2]
json.dump(m, open(sys.argv[1], "w"), indent=2); print(json.dumps(m))
PY
  # new checkpoint version (model the next retrain starts from)
  CK=$(mktemp -d); cp "$OUT/model.pt" "$OUT/metrics.json" "$CK/"
  echo "Checkpoint of the deployed model ($ROLL)." > "$CK/CHECKPOINT.md"
  printf '{"title":"%s-checkpoint","id":"%s","licenses":[{"name":"CC0-1.0"}]}\n' "$ROLL" "$CKPT_DS" > "$CK/dataset-metadata.json"
  kaggle datasets version -p "$CK" -m "build-$BUILD_NUMBER acc=$NEW"

  cp "$OUT/model.pt" "$OUT/metrics.json" .
  echo "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
  docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
  docker push "$IMAGE:build-$BUILD_NUMBER"
  docker push "$IMAGE:latest"
  docker logout || true
  docker rm -f food101 || true
  docker run -d --name food101 --restart always -p "$PORT:8000" "$IMAGE:build-$BUILD_NUMBER"
  for _ in $(seq 1 30); do curl -sf "$APP_URL/accuracy" && echo && break; sleep 3; done
  echo "model deployed"
else
  echo "model rejected"
fi
