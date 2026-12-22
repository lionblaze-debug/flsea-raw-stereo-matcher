#!/usr/bin/env bash
#SBATCH --job-name=raw_temporal_screen
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=raw_temporal_screen-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$ARC_DEPTH_ROOT"

ARM="${1:?arm required}"
SEED="${2:-20261219}"
MAX_STEPS="${MAX_STEPS:-1000}"
EVAL_EVERY="${EVAL_EVERY:-100}"

DEVICE=cuda \
MAX_STEPS="$MAX_STEPS" \
EVAL_EVERY="$EVAL_EVERY" \
bash scripts/train_raw_within3_balanced_continue_cpu_hpc.sbatch \
  "$ARM" "$SEED"

