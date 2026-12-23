#!/usr/bin/env bash
#SBATCH --job-name=adapt_squid_ssl
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=adapt_squid_ssl-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$ARC_DEPTH_ROOT"

SQUID="$HOME/project/datasets/SQUID/SQUID_rec"
OUT_ROOT="${OUT_ROOT:-$ARC_DEPTH_ROOT/runs/SQUID_SELF_SUPERVISED_ADAPT_20261223}"
SEED="${SEED:-20261219}"
FOLDS="${FOLDS:-0,1,2,3}"
MAX_STEPS="${MAX_STEPS:-100}"
EVAL_STEPS="${EVAL_STEPS:-0,10,20,50,100}"
EVAL_MAX_FRAMES="${EVAL_MAX_FRAMES:-0}"
LR="${LR:-1e-5}"
BATCH_SIZE="${BATCH_SIZE:-2}"
DEVICE="${DEVICE:-cuda}"
TRAINABLE="${TRAINABLE:-all}"
ANCHOR_MODE="${ANCHOR_MODE:-none}"
ANCHOR_WEIGHT="${ANCHOR_WEIGHT:-1.0}"

baseline_ckpt="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/within3_balanced_20261221/baseline_long/seed${SEED}/best.pt"
w075_ckpt="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/bilateral_budget_ablation_20261223/left_w075/seed${SEED}/best.pt"

python -u scripts/adapt_squid_self_supervised.py \
  --squid-root "$SQUID" \
  --checkpoint "baseline_long=$baseline_ckpt" \
  --checkpoint "tracked_w075=$w075_ckpt" \
  --out "$OUT_ROOT" \
  --folds "$FOLDS" \
  --max-steps "$MAX_STEPS" \
  --eval-steps "$EVAL_STEPS" \
  --eval-max-frames "$EVAL_MAX_FRAMES" \
  --lr "$LR" \
  --batch-size "$BATCH_SIZE" \
  --height 360 \
  --seed "$SEED" \
  --trainable "$TRAINABLE" \
  --anchor-mode "$ANCHOR_MODE" \
  --anchor-weight "$ANCHOR_WEIGHT" \
  --device "$DEVICE"
