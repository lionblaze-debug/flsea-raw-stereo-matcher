#!/usr/bin/env bash
#SBATCH --job-name=eval_squid_zero
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=eval_squid_zero-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$ARC_DEPTH_ROOT"

SQUID="$HOME/project/datasets/SQUID/SQUID_rec"
OUT_ROOT="${OUT_ROOT:-$ARC_DEPTH_ROOT/runs/SQUID_ZERO_SHOT_20261223}"
SEEDS="${SEEDS:-20261219 20261220 20261221}"
MAX_FRAMES="${MAX_FRAMES:-0}"
PRESERVE_ASPECT="${PRESERVE_ASPECT:-0}"

for seed in $SEEDS; do
  baseline_ckpt="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/within3_balanced_20261221/baseline_long/seed${seed}/best.pt"
  w075_ckpt="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/bilateral_budget_ablation_20261223/left_w075/seed${seed}/best.pt"
  extra_args=()
  if [ "$PRESERVE_ASPECT" = "1" ]; then
    extra_args+=(--preserve-aspect)
  fi
  python -u scripts/eval_squid_zero_shot.py \
    --squid-root "$SQUID" \
    --checkpoint "$baseline_ckpt" \
    --out "$OUT_ROOT/baseline_long/seed${seed}/metrics.json" \
    --height 360 \
    --width 640 \
    "${extra_args[@]}" \
    --max-frames-per-scene "$MAX_FRAMES" \
    --device cuda
  python -u scripts/eval_squid_zero_shot.py \
    --squid-root "$SQUID" \
    --checkpoint "$w075_ckpt" \
    --out "$OUT_ROOT/tracked_w075/seed${seed}/metrics.json" \
    --height 360 \
    --width 640 \
    "${extra_args[@]}" \
    --max-frames-per-scene "$MAX_FRAMES" \
    --device cuda
done
