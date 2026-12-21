#!/usr/bin/env bash
#SBATCH --job-name=within3_bal_stage1
#SBATCH --partition=xh321
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=within3_bal_stage1-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
cd "$ARC_DEPTH_ROOT"

SEED="${1:?seed required}"
TAG="${TAG:-within3_balanced_20261221}"
PROTOCOL="$ARC_DEPTH_ROOT/manifests_protocols/within3_temporal"
OUT="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/${TAG}/stage1/seed${SEED}"
MAX_STEPS="${MAX_STEPS:-400}"
EVAL_EVERY="${EVAL_EVERY:-100}"
mkdir -p "$OUT"

python -u scripts/train_raw_separate_stereo_matcher.py \
  --root "$ARC_DEPTH_DATA" \
  --project-root "$ARC_DEPTH_ROOT" \
  --fold-root "$PROTOCOL" \
  --fold 0 \
  --out "$OUT" \
  --height 360 \
  --width 640 \
  --train-frames 256 \
  --val-frames 32 \
  --balanced-train-sampling \
  --balanced-val-sampling \
  --val-manifest-name val_eval.jsonl \
  --max-points 256 \
  --batch-size 2 \
  --epochs 20 \
  --max-steps "$MAX_STEPS" \
  --lr 5e-4 \
  --eval-every "$EVAL_EVERY" \
  --input-mode rgb \
  --anchor-weight 1.0 \
  --anchor-ce-ratio 1.0 \
  --anchor-log-depth-ratio 0.5 \
  --photo-weight 0.10 \
  --census-weight 0.05 \
  --lr-consistency-weight 0.05 \
  --smooth-weight 0.005 \
  --contrastive-weight 0.05 \
  --contrastive-temperature 0.10 \
  --boundary-anchor-weight 2.0 \
  --boundary-neighbor-radius 16.0 \
  --boundary-depth-ratio 1.25 \
  --seed "$SEED" \
  --device cpu
