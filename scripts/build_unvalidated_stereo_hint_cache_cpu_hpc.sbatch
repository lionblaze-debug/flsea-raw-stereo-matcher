#!/usr/bin/env bash
#SBATCH --job-name=build_unvalidated_hints
#SBATCH --partition=xh321
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=build_unvalidated_hints-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "$ARC_DEPTH_ROOT"

OUT="$ARC_DEPTH_ROOT/sparse_anchors/UNVALIDATED_STEREO_HINTS_FULL"
python -u scripts/build_unvalidated_stereo_hint_cache.py \
  --root "$ARC_DEPTH_DATA" \
  --fold-root "$ARC_DEPTH_ROOT/manifests_protocols/folds" \
  --target-manifest "$ARC_DEPTH_ROOT/manifests_protocols/within3_temporal/train_triplets.jsonl" \
  --temporal-cache-root "$ARC_DEPTH_ROOT/sparse_anchors/P8_TEMPORAL_TRACKS_FIXED" \
  --semidense-root "$ARC_DEPTH_ROOT/sparse_anchors/P10_STEREO_TRAIN/semidense" \
  --out "$OUT" \
  --height 320 \
  --width 640 \
  --max-features 5000 \
  --ratio 0.80 \
  --max-points-per-frame 512 \
  --budget-mode all_candidates \
  --workers "${SLURM_CPUS_PER_TASK:-16}"
