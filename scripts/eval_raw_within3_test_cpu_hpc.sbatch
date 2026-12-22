#!/usr/bin/env bash
#SBATCH --job-name=eval_within3
#SBATCH --partition=xh321
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=eval_within3-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
cd "$ARC_DEPTH_ROOT"

ARM="${1:?arm required: baseline or ace02}"
SEED="${2:?seed required}"
TAG="${3:-within3_20261221}"
MANIFEST_NAME="${4:-test_eval.jsonl}"
SUBDIR="${5:-eval_test}"
DEVICE="${DEVICE:-cpu}"
PROTOCOL="$ARC_DEPTH_ROOT/manifests_protocols/within3_temporal"
RUN_DIR="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/${TAG}/${ARM}/seed${SEED}"
CKPT="$RUN_DIR/best.pt"
if [[ ! -f "$CKPT" ]]; then
  CKPT="$RUN_DIR/latest.pt"
fi
if [[ ! -f "$CKPT" ]]; then
  echo "missing checkpoint under $RUN_DIR" >&2
  exit 3
fi

for SCENE in canyon1 canyon2 rock_garden2; do
  OUT="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/${TAG}/${SUBDIR}/${ARM}/seed${SEED}/${SCENE}"
  mkdir -p "$OUT"
  python -u scripts/train_raw_separate_stereo_matcher.py \
    --root "$ARC_DEPTH_DATA" \
    --project-root "$ARC_DEPTH_ROOT" \
    --fold-root "$PROTOCOL" \
    --fold 0 \
    --out "$OUT" \
    --init-checkpoint "$CKPT" \
    --height 360 \
    --width 640 \
    --val-frames 64 \
    --val-manifest-name "$MANIFEST_NAME" \
    --val-scene "$SCENE" \
    --max-points 256 \
    --batch-size 2 \
    --input-mode rgb \
    --eval-only \
    --device "$DEVICE"
done
