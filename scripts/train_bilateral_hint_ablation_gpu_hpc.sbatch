#!/usr/bin/env bash
#SBATCH --job-name=bilateral_hint_gpu
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=bilateral_hint_gpu-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$ARC_DEPTH_ROOT"

PROTOCOL="$ARC_DEPTH_ROOT/manifests_protocols/within3_temporal"
STAGE1="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/within3_balanced_20261221/stage1/seed20261219/best.pt"
OUT="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/bilateral_hint_ablation_20261223/baseline_long_temporal_bilateral/seed20261219"
mkdir -p "$OUT"

python -u scripts/train_raw_separate_stereo_matcher.py \
  --root "$ARC_DEPTH_DATA" \
  --project-root "$ARC_DEPTH_ROOT" \
  --fold-root "$PROTOCOL" \
  --fold 0 \
  --out "$OUT" \
  --init-checkpoint "$STAGE1" \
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
  --max-steps 1000 \
  --lr 1e-4 \
  --eval-every 100 \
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
  --dense-visibility-floor 0.20 \
  --occlusion-temperature 0.25 \
  --boundary-anchor-weight 2.0 \
  --boundary-neighbor-radius 48.0 \
  --boundary-depth-ratio 1.25 \
  --temporal-track-root "$ARC_DEPTH_ROOT/sparse_anchors/UNVALIDATED_STEREO_HINTS_FULL" \
  --temporal-track-weight 0.25 \
  --temporal-track-right-root "$ARC_DEPTH_ROOT/sparse_anchors/RIGHT_TRACK_HINTS_WITHIN3" \
  --temporal-track-right-weight 0.25 \
  --temporal-track-mode real \
  --temporal-track-warmup-steps 100 \
  --temporal-track-ramp-steps 200 \
  --temporal-track-min-points 8 \
  --seed 20261219 \
  --device cuda
