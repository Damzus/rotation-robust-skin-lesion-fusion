#!/bin/bash
# EC2 user-data for one training run. aws/launch_job.py fills the __PLACEHOLDERS__.
#
# Lifecycle: install deps -> fetch code + data from S3 -> resume state from S3 if any ->
# train (state synced to S3 every few minutes and immediately on a spot interruption
# notice) -> upload results -> power off. The launch template sets shutdown behaviour to
# TERMINATE, so powering off deletes the instance and its disk: nothing bills afterwards.
set -uo pipefail

BUCKET="__BUCKET__"
RUN_ID="__RUN_ID__"
CODE_KEY="__CODE_KEY__"
MAX_MINUTES="__MAX_MINUTES__"
TRAIN_ARGS="__TRAIN_ARGS__"
# Optional: base64 of a custom bash command run INSTEAD of training (e.g. an eval job).
# It runs in $WORK with $PY set and must write out/metrics.json (the completion marker).
JOB_CMD_B64="__JOB_CMD_B64__"

S3_RUN="s3://${BUCKET}/runs/${RUN_ID}"
WORK=/opt/job
LOG=/var/log/skinlesion-job.log
mkdir -p "$WORK"
exec > >(tee -a "$LOG") 2>&1
echo "=== job ${RUN_ID} starting $(date -u) ==="

# Hard cost cap: power off after MAX_MINUTES no matter what (hung job, bug, etc.).
shutdown -h "+${MAX_MINUTES}" "skinlesion max runtime reached" || true

finish() {
  rc=$?
  echo "=== job ending rc=${rc} $(date -u) ==="
  aws s3 cp "$LOG" "${S3_RUN}/job.log" --only-show-errors || true
  sync
  shutdown -h now
}
trap finish EXIT

# Already completed in an earlier session? Then there's nothing to do.
if aws s3 ls "${S3_RUN}/metrics.json" >/dev/null 2>&1; then
  echo "metrics.json already in S3 - run is complete, exiting."
  exit 0
fi

# ---- Python environment (Deep Learning AMI ships PyTorch + CUDA) ----
PY=""
for cand in /opt/pytorch/bin/python /opt/conda/envs/pytorch/bin/python python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import torch" 2>/dev/null; then PY="$cand"; break; fi
done
[ -z "$PY" ] && { echo "no python with torch found"; exit 1; }
echo "python: $PY"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
"$PY" -m pip install --quiet --disable-pip-version-check \
  "transformers>=4.36,<5" efficientnet_pytorch scikit-learn matplotlib seaborn tensorboard tqdm opencv-python-headless \
  || { echo "pip install failed"; exit 1; }
# transformers 5.x renamed the ViT modules (vit.encoder.layer.* -> vit.layers.*), so the Paper 2
# checkpoints (trained under 4.x) no longer load and new runs would not match the original code path.
"$PY" -c "import transformers, torchvision, sklearn; print('transformers', transformers.__version__, '| torchvision', torchvision.__version__, '| sklearn', sklearn.__version__)"

# ---- Code + data ----
cd "$WORK"
aws s3 cp "s3://${BUCKET}/${CODE_KEY}" code.tar.gz --only-show-errors && tar -xzf code.tar.gz || { echo "code fetch failed"; exit 1; }
aws s3 sync "s3://${BUCKET}/data/ham10000" /data/ham_raw --only-show-errors || { echo "data fetch failed"; exit 1; }
# Decode + resize every image once (bit-identical to the in-pipeline Resize, verified) so the
# 4 vCPUs stop re-decoding 600x450 JPEGs every epoch.
"$PY" scripts/preresize_images.py --src /data/ham_raw --dst /data/ham_224 --size 224 --verify 64 \
  || { echo "pre-resize failed"; exit 1; }
"$PY" scripts/make_lesion_split.py --metadata /dev/null --image-dirs /data/ham_224 \
  --csv "__SPLIT_CSV__" --from-csv --materialize /data/ham_lesion || { echo "split failed"; exit 1; }
echo "lesion split: __SPLIT_CSV__"

# ---- Resume state from a previous (interrupted) session ----
mkdir -p ckpt
aws s3 cp "${S3_RUN}/last.pth" ckpt/last.pth --only-show-errors 2>/dev/null && echo "resume state downloaded"
aws s3 cp "${S3_RUN}/best.pth" ckpt/best.pth --only-show-errors 2>/dev/null && echo "best checkpoint downloaded"

push_state() {
  # Copy to a temp name first so an upload never races a half-written file.
  for f in last.pth best.pth; do
    if [ -f "ckpt/$f" ]; then cp "ckpt/$f" "ckpt/.up_$f" && aws s3 cp "ckpt/.up_$f" "${S3_RUN}/$f" --only-show-errors; rm -f "ckpt/.up_$f"; fi
  done
}

# Background: sync state every 10 min, and at once on a spot interruption notice (2-min warning).
(
  last_sync=$(date +%s)
  while sleep 5; do
    TOKEN=$(curl -s -X PUT "http://169.254.169.254/latest/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 300")
    if curl -s -f -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/spot/instance-action >/dev/null 2>&1; then
      echo "spot interruption notice - pushing state"; push_state; aws s3 cp "$LOG" "${S3_RUN}/job.log" --only-show-errors; exit 0
    fi
    now=$(date +%s)
    if [ $((now - last_sync)) -ge 600 ]; then push_state; aws s3 cp "$LOG" "${S3_RUN}/job.log" --only-show-errors; last_sync=$now; fi
  done
) &
SYNC_PID=$!

# ---- Train + evaluate (or a custom command) ----
export PYTHONIOENCODING=utf-8
export PYTHONUNBUFFERED=1   # otherwise epoch lines sit in the pipe buffer and the live log looks stalled
export PY BUCKET S3_RUN
mkdir -p out
if [ -n "$JOB_CMD_B64" ]; then
  JOB_CMD=$(echo "$JOB_CMD_B64" | base64 -d)
  echo "custom job command:"; echo "$JOB_CMD"
  bash -c "set -euo pipefail; $JOB_CMD"
  TRAIN_RC=$?
else
  # shellcheck disable=SC2086
  "$PY" scripts/train.py --data-dir /data/ham_lesion --final-eval-split test \
    --best-model-path ckpt/best.pth --resume-path ckpt/last.pth --metrics-json out/metrics.json \
    ${TRAIN_ARGS}
  TRAIN_RC=$?
fi
kill "$SYNC_PID" 2>/dev/null || true

if [ "$TRAIN_RC" -ne 0 ]; then
  echo "train.py failed rc=${TRAIN_RC}; pushing state for inspection/resume"
  push_state
  # keep partial outputs (never metrics.json, which marks a run complete)
  [ -d out ] && aws s3 sync out "${S3_RUN}/out_partial" --only-show-errors --exclude metrics.json
  exit "$TRAIN_RC"
fi

# ---- Upload results (metrics.json last: its presence marks the run complete) ----
[ -f ckpt/best.pth ] && aws s3 cp ckpt/best.pth "${S3_RUN}/best.pth" --only-show-errors
[ -d runs ] && aws s3 sync runs "${S3_RUN}/runs" --only-show-errors   # includes tensorboard loss curves (small)
aws s3 sync out "${S3_RUN}/out" --only-show-errors --exclude metrics.json
[ -f out/metrics.json ] || { echo "job finished but wrote no out/metrics.json"; exit 1; }
aws s3 cp out/metrics.json "${S3_RUN}/metrics.json" --only-show-errors
aws s3 rm "${S3_RUN}/last.pth" --only-show-errors || true   # resume state no longer needed
echo "results uploaded to ${S3_RUN}"
