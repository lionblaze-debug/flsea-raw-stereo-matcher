#!/usr/bin/env bash
#SBATCH --job-name=audit_cycle_within3
#SBATCH --partition=xh321
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=audit_cycle_within3-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
cd "$ARC_DEPTH_ROOT"

ARM="${1:?arm required}"
SEED="${2:?seed required}"
TAG="${3:-within3_balanced_20261221}"
FRAMES="${FRAMES_PER_SCENE:-32}"
OUT="$ARC_DEPTH_ROOT/results/CYCLE_VISIBILITY_WITHIN3_20261221/${ARM}/seed${SEED}/audit.json"
mkdir -p "$(dirname "$OUT")"

python -u scripts/audit_within3_cycle_visibility.py \
  --root "$ARC_DEPTH_DATA" \
  --project-root "$ARC_DEPTH_ROOT" \
  --tag "$TAG" \
  --arm "$ARM" \
  --seed "$SEED" \
  --manifest-name test_eval_valid.jsonl \
  --scenes canyon1 canyon2 rock_garden2 \
  --frames-per-scene "$FRAMES" \
  --height 360 \
  --width 640 \
  --device cpu \
  --out "$OUT"
