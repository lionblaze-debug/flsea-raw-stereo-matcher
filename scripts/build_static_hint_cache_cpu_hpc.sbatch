#!/usr/bin/env bash
#SBATCH --job-name=build_static_hints
#SBATCH --partition=xh321
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=build_static_hints-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "$ARC_DEPTH_ROOT"

OUT="$ARC_DEPTH_ROOT/sparse_anchors/STATIC_RANDOM_SEMIDENSE_HINTS_FULL"
python -u scripts/build_static_hint_cache.py \
  --root "$ARC_DEPTH_DATA" \
  --semidense-root "$ARC_DEPTH_ROOT/sparse_anchors/P10_STEREO_TRAIN/semidense" \
  --tracked-cache-root "$ARC_DEPTH_ROOT/sparse_anchors/UNVALIDATED_STEREO_HINTS_FULL" \
  --target-manifest "$ARC_DEPTH_ROOT/manifests_protocols/within3_temporal/train_triplets.jsonl" \
  --out "$OUT" \
  --height 320 \
  --width 640 \
  --max-features 5000 \
  --max-points-per-frame 512 \
  --selection-mode random_semidense \
  --workers "${SLURM_CPUS_PER_TASK:-16}"
