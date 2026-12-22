#!/usr/bin/env bash
#SBATCH --job-name=eval_raw_loso3
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=eval_raw_loso3-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$ARC_DEPTH_ROOT"

ARM="${1:?arm required}"
FOLD="${2:?fold required}"
SEED="${3:-20261219}"
PROTOCOL="$ARC_DEPTH_ROOT/manifests_protocols/loso3_folds/fold${FOLD}"
CKPT="$ARC_DEPTH_ROOT/runs/RAW_LOSO3_20261222/${ARM}/fold${FOLD}/seed${SEED}/best.pt"
OUT="$ARC_DEPTH_ROOT/runs/RAW_LOSO3_20261222/eval_test_valid/${ARM}/fold${FOLD}/seed${SEED}"
mkdir -p "$OUT"

python -u scripts/train_raw_separate_stereo_matcher.py \
  --root "$ARC_DEPTH_DATA" \
  --project-root "$ARC_DEPTH_ROOT" \
  --fold-root "$PROTOCOL" \
  --fold "$FOLD" \
  --out "$OUT" \
  --init-checkpoint "$CKPT" \
  --height 360 \
  --width 640 \
  --val-frames 64 \
  --val-manifest-name test_eval_valid.jsonl \
  --max-points 256 \
  --batch-size 2 \
  --input-mode rgb \
  --eval-only \
  --device cuda

