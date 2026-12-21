#!/usr/bin/env bash
#SBATCH --job-name=vis_raw_examples
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=vis_raw_examples-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$ARC_DEPTH_ROOT"

OUT="$ARC_DEPTH_ROOT/results/VISUALIZATION_EXAMPLES_20261222/raw_ace02"
mkdir -p "$OUT"

python -u scripts/visualize_raw_stereo_examples.py \
  --root "$ARC_DEPTH_DATA" \
  --project-root "$ARC_DEPTH_ROOT" \
  --out "$OUT" \
  --checkpoint "$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/within3_balanced_20261221/ace02/seed20261219/best.pt" \
  --manifest "$ARC_DEPTH_ROOT/manifests_protocols/within3_temporal/test_eval_valid.jsonl" \
  --arm-label ace02 \
  --height 360 \
  --width 640 \
  --frames-per-scene 6 \
  --keep-per-scene 2 \
  --device cuda

