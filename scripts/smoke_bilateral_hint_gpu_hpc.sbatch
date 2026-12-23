#!/usr/bin/env bash
#SBATCH --job-name=bilateral_hint_smoke
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=bilateral_hint_smoke-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$ARC_DEPTH_ROOT"

OUT="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/RIGHT_HINT_TRAIN_SMOKE"
rm -rf "$OUT"
python -u scripts/train_raw_separate_stereo_matcher.py \
  --root "$ARC_DEPTH_DATA" \
  --project-root "$ARC_DEPTH_ROOT" \
  --fold-root "$ARC_DEPTH_ROOT/manifests_protocols/within3_temporal" \
  --fold 0 \
  --out "$OUT" \
  --init-checkpoint "$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/within3_balanced_20261221/stage1/seed20261219/best.pt" \
  --height 360 \
  --width 640 \
  --train-frames 4 \
  --val-frames 2 \
  --balanced-train-sampling \
  --balanced-val-sampling \
  --val-manifest-name val_eval.jsonl \
  --max-points 64 \
  --batch-size 2 \
  --epochs 1 \
  --max-steps 2 \
  --lr 1e-4 \
  --eval-every 1 \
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
  --boundary-neighbor-radius 48.0 \
  --boundary-depth-ratio 1.25 \
  --temporal-track-root "$ARC_DEPTH_ROOT/sparse_anchors/UNVALIDATED_STEREO_HINTS_FULL" \
  --temporal-track-weight 0.25 \
  --temporal-track-right-root "$ARC_DEPTH_ROOT/sparse_anchors/RIGHT_TRACK_HINTS_WITHIN3" \
  --temporal-track-right-weight 0.25 \
  --temporal-track-mode real \
  --temporal-track-warmup-steps 0 \
  --temporal-track-ramp-steps 1 \
  --temporal-track-min-points 2 \
  --seed 20261219 \
  --device cuda
