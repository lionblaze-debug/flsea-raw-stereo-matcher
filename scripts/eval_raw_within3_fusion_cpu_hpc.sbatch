#!/usr/bin/env bash
#SBATCH --job-name=eval_within3_fusion
#SBATCH --partition=xh321
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=eval_within3_fusion-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
cd "$ARC_DEPTH_ROOT"

MODE="${1:?mode required: log_depth or weight}"
SEED="${2:?seed required}"
TAG="${3:-within3_balanced_20261221}"
ALPHA="${ALPHA:-0.5}"
PROTOCOL="$ARC_DEPTH_ROOT/manifests_protocols/within3_temporal"
BASE="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/${TAG}/baseline/seed${SEED}/best.pt"
ACE="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/${TAG}/ace02/seed${SEED}/best.pt"

if [[ ! -f "$BASE" || ! -f "$ACE" ]]; then
  echo "missing fusion checkpoints for seed $SEED" >&2
  echo "base=$BASE" >&2
  echo "ace=$ACE" >&2
  exit 3
fi

OUT_ROOT="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/${TAG}/fusion_diag/${MODE}/alpha${ALPHA}/seed${SEED}"

for SCENE in canyon1 canyon2 rock_garden2; do
  OUT="$OUT_ROOT/$SCENE"
  mkdir -p "$OUT"
  python -u scripts/train_raw_separate_stereo_matcher.py \
    --root "$ARC_DEPTH_DATA" \
    --project-root "$ARC_DEPTH_ROOT" \
    --fold-root "$PROTOCOL" \
    --fold 0 \
    --out "$OUT" \
    --init-checkpoint "$BASE" \
    --fusion-checkpoint "$ACE" \
    --fusion-mode "$MODE" \
    --fusion-alpha "$ALPHA" \
    --height 360 \
    --width 640 \
    --val-frames 64 \
    --val-manifest-name test_eval.jsonl \
    --val-scene "$SCENE" \
    --max-points 256 \
    --batch-size 2 \
    --input-mode rgb \
    --eval-only \
    --device cpu
done
