#!/usr/bin/env bash
#SBATCH --job-name=raw_loso3_stage1
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=raw_loso3_stage1-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$ARC_DEPTH_ROOT"

FOLD="${1:?fold required}"
SEED="${2:-20261219}"
PROTOCOL="$ARC_DEPTH_ROOT/manifests_protocols/loso3_folds/fold${FOLD}"
OUT="$ARC_DEPTH_ROOT/runs/RAW_LOSO3_20261222/stage1/fold${FOLD}/seed${SEED}"
mkdir -p "$OUT"

python -u scripts/train_raw_separate_stereo_matcher.py \
  --root "$ARC_DEPTH_DATA" \
  --project-root "$ARC_DEPTH_ROOT" \
  --fold-root "$PROTOCOL" \
  --fold "$FOLD" \
  --out "$OUT" \
  --height 360 \
  --width 640 \
  --train-frames 256 \
  --val-frames 32 \
  --balanced-train-sampling \
  --balanced-val-sampling \
  --val-manifest-name val_eval_valid.jsonl \
  --max-points 256 \
  --batch-size 2 \
  --epochs 20 \
  --max-steps 400 \
  --lr 5e-4 \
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
  --boundary-anchor-weight 2.0 \
  --boundary-neighbor-radius 16.0 \
  --boundary-depth-ratio 1.25 \
  --seed "$SEED" \
  --device cuda

