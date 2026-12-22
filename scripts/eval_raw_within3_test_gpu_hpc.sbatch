#!/usr/bin/env bash
#SBATCH --job-name=eval_within3_gpu
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=eval_within3_gpu-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$ARC_DEPTH_ROOT"

ARM="${1:?arm required}"
SEED="${2:?seed required}"
TAG="${3:-within3_balanced_20261221}"
MANIFEST_NAME="${4:-test_eval_valid.jsonl}"
SUBDIR="${5:-eval_test_valid}"

DEVICE=cuda \
bash scripts/eval_raw_within3_test_cpu_hpc.sbatch \
  "$ARM" "$SEED" "$TAG" "$MANIFEST_NAME" "$SUBDIR"

