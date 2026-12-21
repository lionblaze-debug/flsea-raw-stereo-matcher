#!/usr/bin/env bash
#SBATCH --job-name=audit_crossline
#SBATCH --partition=xh321
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=audit_crossline-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
cd "$ARC_DEPTH_ROOT"

SCENE="${1:?scene required}"
SEED="${2:-20261219}"
TAG="${3:-within3_balanced_20261221}"
FRAMES="${FRAMES_PER_SCENE:-32}"
OUT="$ARC_DEPTH_ROOT/results/CROSSLINE_COMPLEMENTARITY_20261221/${SCENE}/seed${SEED}/audit.json"
mkdir -p "$(dirname "$OUT")"

python -u scripts/audit_crossline_complementarity.py \
  --root "$ARC_DEPTH_DATA" \
  --project-root "$ARC_DEPTH_ROOT" \
  --tag "$TAG" \
  --current-arms baseline ace02 \
  --current-seed "$SEED" \
  --old-models hupf p8 agdd_grad \
  --manifest-name test_eval_valid.jsonl \
  --scenes "$SCENE" \
  --frames-per-scene "$FRAMES" \
  --height 360 \
  --width 640 \
  --old-height 320 \
  --old-width 640 \
  --alphas 0.25 0.5 0.75 \
  --device cpu \
  --out "$OUT"
