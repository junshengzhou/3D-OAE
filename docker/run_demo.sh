#!/usr/bin/env bash
# Evaluate the released 3D-OAE checkpoints with the authors' code. See the Dockerfile header.
# usage: run_demo.sh [prepare|cls|svm|seg|summary ...]   (default: all)
# Environment: DATA_DIR (/data), OUT_DIR (/out), SEEDS ("0 1 2")
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${DATA_DIR:-/data}"
OUT_DIR="${OUT_DIR:-/out}"
SEEDS="${SEEDS:-0 1 2}"
if [ $# -gt 0 ]; then STEPS="$*"; else STEPS="prepare cls svm seg summary"; fi

# The authors' code writes into the current directory: work in a copy, for any user id.
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
export HOME="$WORK"
cp -r "$REPO" "$WORK/repo"
cd "$WORK/repo"
MODELNET=data/ModelNet/modelnet40_normal_resampled
for split in train test; do
  ln -sfn "$DATA_DIR/modelnet/modelnet40_${split}_8192pts_fps.dat" "$MODELNET/modelnet40_${split}_8192pts_fps.dat"
done
mkdir -p PATH
ln -sfn "$DATA_DIR/shapenetpart" PATH/shapenetpart

evaluate() {  # mode, checkpoint
  local seed
  for seed in $SEEDS; do
    mkdir -p "$OUT_DIR/$1/seed$seed"
    timeout 3000 python3 docker/eval/run_authors.py "$1" --ckpt "$DATA_DIR/ckpts/$2" \
      --out "$OUT_DIR/$1/seed$seed" --seed "$seed" 2>&1 | tee "$OUT_DIR/$1/seed$seed/log.txt"
  done
}

status=0
for step in $STEPS; do
  case "$step" in
    prepare) python3 docker/eval/make_modelnet_train.py "$DATA_DIR/modelnet" "$MODELNET" ;;
    cls) evaluate cls Transformer_ft.pth ;;
    svm) evaluate svm 3D-OAE-2k.pth ;;
    seg) evaluate seg Transformer_seg.pth ;;
    summary) python3 docker/eval/summary.py "$OUT_DIR" || status=$? ;;
    *) echo "unknown step: $step" >&2; exit 2 ;;
  esac
done
exit "$status"
