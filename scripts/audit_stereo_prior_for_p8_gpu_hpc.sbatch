#!/usr/bin/env bash
#SBATCH --job-name=stereo_prior_p8
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=stereo_prior_p8-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$ARC_DEPTH_ROOT"

OUT="$ARC_DEPTH_ROOT/results/STEREO_PRIOR_FOR_P8_20261222/audit.json"
mkdir -p "$(dirname "$OUT")"

python -u scripts/audit_stereo_prior_for_p8.py \
  --root "$ARC_DEPTH_DATA" \
  --project-root "$ARC_DEPTH_ROOT" \
  --tag within3_balanced_20261221 \
  --arm ace02 \
  --seed 20261219 \
  --manifest-name test_eval_valid.jsonl \
  --scenes canyon1 canyon2 rock_garden2 \
  --frames-per-scene 16 \
  --pixels-per-frame 1000 \
  --device cuda \
  --out "$OUT"

