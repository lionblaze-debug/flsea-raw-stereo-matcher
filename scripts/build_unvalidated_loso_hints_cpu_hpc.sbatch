#!/usr/bin/env bash
#SBATCH --job-name=build_loso_hints
#SBATCH --partition=xh321
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=build_loso_hints-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "$ARC_DEPTH_ROOT"

TARGET="/tmp/loso3_train_targets_20261223.jsonl"
cat \
  "$ARC_DEPTH_ROOT/manifests_protocols/loso3_folds/fold0/train_triplets.jsonl" \
  "$ARC_DEPTH_ROOT/manifests_protocols/loso3_folds/fold1/train_triplets.jsonl" \
  "$ARC_DEPTH_ROOT/manifests_protocols/loso3_folds/fold2/train_triplets.jsonl" \
  > "$TARGET"

OUT="$ARC_DEPTH_ROOT/sparse_anchors/UNVALIDATED_STEREO_HINTS_LOSO_FULL"
python -u scripts/build_unvalidated_stereo_hint_cache.py \
  --root "$ARC_DEPTH_DATA" \
  --fold-root "$ARC_DEPTH_ROOT/manifests_protocols/folds" \
  --target-manifest "$TARGET" \
  --temporal-cache-root "$ARC_DEPTH_ROOT/sparse_anchors/P8_TEMPORAL_TRACKS_FIXED" \
  --semidense-root "$ARC_DEPTH_ROOT/sparse_anchors/P10_STEREO_TRAIN/semidense" \
  --out "$OUT" \
  --height 320 \
  --width 640 \
  --max-features 5000 \
  --ratio 0.80 \
  --max-points-per-frame 512 \
  --budget-mode all_candidates \
  --allow-missing-temporal-cache \
  --workers "${SLURM_CPUS_PER_TASK:-16}"
