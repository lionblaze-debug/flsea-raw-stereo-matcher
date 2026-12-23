#!/usr/bin/env bash
#SBATCH --job-name=build_right_hints
#SBATCH --partition=xh321
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=build_right_hints-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "$ARC_DEPTH_ROOT"

OUT="$ARC_DEPTH_ROOT/sparse_anchors/RIGHT_TRACK_HINTS_WITHIN3"
python -u scripts/build_right_track_hint_cache.py \
  --root "$ARC_DEPTH_DATA" \
  --fold-root "$ARC_DEPTH_ROOT/manifests_protocols/folds" \
  --target-manifest "$ARC_DEPTH_ROOT/manifests_protocols/within3_temporal/train_triplets.jsonl" \
  --left-hint-root "$ARC_DEPTH_ROOT/sparse_anchors/UNVALIDATED_STEREO_HINTS_FULL" \
  --out "$OUT" \
  --height 360 \
  --width 640 \
  --max-temporal-features 5000 \
  --temporal-ratio 0.80 \
  --max-stereo-features 4000 \
  --stereo-ratio 0.75 \
  --sampson-px 1.5 \
  --reprojection-px 1.5 \
  --soft-filter-scale 0.75 \
  --min-depth 0.5 \
  --max-depth 12.0 \
  --min-stereo-points 4 \
  --max-stereo-points 256 \
  --max-hint-points 512 \
  --radius-px 12.0 \
  --color-tau 0.08 \
  --color-max 0.12 \
  --workers "${SLURM_CPUS_PER_TASK:-16}"
