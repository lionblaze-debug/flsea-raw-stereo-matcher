#!/usr/bin/env bash
#SBATCH --job-name=within3_bal_cont
#SBATCH --partition=xh321
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=within3_bal_cont-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
cd "$ARC_DEPTH_ROOT"

ARM="${1:?arm required: baseline, baseline_long, baseline_long_temporal variants, ace00, ace02, ce1_photo, mid, vis_mild, or vis_sharp}"
SEED="${2:?seed required}"
TAG="${TAG:-within3_balanced_20261221}"
DEVICE="${DEVICE:-cpu}"
TEMPORAL_TRACK_ROOT="${TEMPORAL_TRACK_ROOT:-$ARC_DEPTH_ROOT/sparse_anchors/P8_TEMPORAL_TRACKS_FIXED}"
TEMPORAL_TRACK_WEIGHT="${TEMPORAL_TRACK_WEIGHT:-0.25}"
TEMPORAL_TRACK_MODE="${TEMPORAL_TRACK_MODE:-real}"
TEMPORAL_TRACK_WARMUP_STEPS="${TEMPORAL_TRACK_WARMUP_STEPS:-100}"
TEMPORAL_TRACK_RAMP_STEPS="${TEMPORAL_TRACK_RAMP_STEPS:-200}"
TEMPORAL_TRACK_MIN_POINTS="${TEMPORAL_TRACK_MIN_POINTS:-8}"
PROTOCOL="$ARC_DEPTH_ROOT/manifests_protocols/within3_temporal"
STAGE1="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/${TAG}/stage1/seed${SEED}"
INIT="$STAGE1/best.pt"
if [[ ! -f "$INIT" ]]; then
  INIT="$STAGE1/latest.pt"
fi
if [[ ! -f "$INIT" ]]; then
  echo "missing stage1 checkpoint under $STAGE1" >&2
  exit 3
fi

DENSE_VISIBILITY_FLOOR=0.20
OCCLUSION_TEMPERATURE=0.25

case "$ARM" in
  baseline)
    ANCHOR_WEIGHT=1.0
    ANCHOR_CE_RATIO=1.0
    PHOTO_WEIGHT=0.10
    CENSUS_WEIGHT=0.05
    CONTRASTIVE_WEIGHT=0.05
    ;;
  baseline_long)
    ANCHOR_WEIGHT=1.0
    ANCHOR_CE_RATIO=1.0
    PHOTO_WEIGHT=0.10
    CENSUS_WEIGHT=0.05
    CONTRASTIVE_WEIGHT=0.05
    ;;
  baseline_long_temporal)
    ANCHOR_WEIGHT=1.0
    ANCHOR_CE_RATIO=1.0
    PHOTO_WEIGHT=0.10
    CENSUS_WEIGHT=0.05
    CONTRASTIVE_WEIGHT=0.05
    ;;
  baseline_long_temporal_w010)
    ANCHOR_WEIGHT=1.0
    ANCHOR_CE_RATIO=1.0
    PHOTO_WEIGHT=0.10
    CENSUS_WEIGHT=0.05
    CONTRASTIVE_WEIGHT=0.05
    TEMPORAL_TRACK_WEIGHT=0.10
    ;;
  baseline_long_temporal_w050)
    ANCHOR_WEIGHT=1.0
    ANCHOR_CE_RATIO=1.0
    PHOTO_WEIGHT=0.10
    CENSUS_WEIGHT=0.05
    CONTRASTIVE_WEIGHT=0.05
    TEMPORAL_TRACK_WEIGHT=0.50
    ;;
  baseline_long_temporal_wrong)
    ANCHOR_WEIGHT=1.0
    ANCHOR_CE_RATIO=1.0
    PHOTO_WEIGHT=0.10
    CENSUS_WEIGHT=0.05
    CONTRASTIVE_WEIGHT=0.05
    TEMPORAL_TRACK_MODE=wrong_frame
    ;;
  baseline_long_temporal_shuffle)
    ANCHOR_WEIGHT=1.0
    ANCHOR_CE_RATIO=1.0
    PHOTO_WEIGHT=0.10
    CENSUS_WEIGHT=0.05
    CONTRASTIVE_WEIGHT=0.05
    TEMPORAL_TRACK_MODE=spatial_shuffle
    ;;
  ace02)
    ANCHOR_WEIGHT=0.1
    ANCHOR_CE_RATIO=0.2
    PHOTO_WEIGHT=1.0
    CENSUS_WEIGHT=0.5
    CONTRASTIVE_WEIGHT=0.01
    ;;
  ace00)
    ANCHOR_WEIGHT=0.1
    ANCHOR_CE_RATIO=0.0
    PHOTO_WEIGHT=1.0
    CENSUS_WEIGHT=0.5
    CONTRASTIVE_WEIGHT=0.01
    ;;
  ce1_photo)
    ANCHOR_WEIGHT=0.1
    ANCHOR_CE_RATIO=1.0
    PHOTO_WEIGHT=1.0
    CENSUS_WEIGHT=0.5
    CONTRASTIVE_WEIGHT=0.01
    ;;
  mid)
    ANCHOR_WEIGHT=0.3
    ANCHOR_CE_RATIO=0.45
    PHOTO_WEIGHT=0.3
    CENSUS_WEIGHT=0.15
    CONTRASTIVE_WEIGHT=0.02
    ;;
  vis_mild)
    ANCHOR_WEIGHT=0.1
    ANCHOR_CE_RATIO=0.2
    PHOTO_WEIGHT=1.0
    CENSUS_WEIGHT=0.5
    CONTRASTIVE_WEIGHT=0.01
    DENSE_VISIBILITY_FLOOR=0.10
    OCCLUSION_TEMPERATURE=0.20
    ;;
  vis_sharp)
    ANCHOR_WEIGHT=0.1
    ANCHOR_CE_RATIO=0.2
    PHOTO_WEIGHT=1.0
    CENSUS_WEIGHT=0.5
    CONTRASTIVE_WEIGHT=0.01
    DENSE_VISIBILITY_FLOOR=0.05
    OCCLUSION_TEMPERATURE=0.10
    ;;
  *)
    echo "unknown arm: $ARM" >&2
    exit 2
    ;;
esac

OUT="$ARC_DEPTH_ROOT/runs/RAW_WITHIN3/${TAG}/${ARM}/seed${SEED}"
MAX_STEPS="${MAX_STEPS:-200}"
EVAL_EVERY="${EVAL_EVERY:-100}"
mkdir -p "$OUT"

temporal_track_args=()
if [[ "$ARM" == baseline_long_temporal* ]]; then
  temporal_track_args+=(
    --temporal-track-root "$TEMPORAL_TRACK_ROOT"
    --temporal-track-weight "$TEMPORAL_TRACK_WEIGHT"
    --temporal-track-mode "$TEMPORAL_TRACK_MODE"
    --temporal-track-warmup-steps "$TEMPORAL_TRACK_WARMUP_STEPS"
    --temporal-track-ramp-steps "$TEMPORAL_TRACK_RAMP_STEPS"
    --temporal-track-min-points "$TEMPORAL_TRACK_MIN_POINTS"
  )
fi

python -u scripts/train_raw_separate_stereo_matcher.py \
  --root "$ARC_DEPTH_DATA" \
  --project-root "$ARC_DEPTH_ROOT" \
  --fold-root "$PROTOCOL" \
  --fold 0 \
  --out "$OUT" \
  --init-checkpoint "$INIT" \
  --height 360 \
  --width 640 \
  --train-frames 256 \
  --val-frames 32 \
  --balanced-train-sampling \
  --balanced-val-sampling \
  --val-manifest-name val_eval.jsonl \
  --max-points 256 \
  --batch-size 2 \
  --epochs 20 \
  --max-steps "$MAX_STEPS" \
  --lr 1e-4 \
  --eval-every "$EVAL_EVERY" \
  --input-mode rgb \
  --anchor-weight "$ANCHOR_WEIGHT" \
  --anchor-ce-ratio "$ANCHOR_CE_RATIO" \
  --anchor-log-depth-ratio 0.5 \
  --photo-weight "$PHOTO_WEIGHT" \
  --census-weight "$CENSUS_WEIGHT" \
  --lr-consistency-weight 0.05 \
  --smooth-weight 0.005 \
  --contrastive-weight "$CONTRASTIVE_WEIGHT" \
  --contrastive-temperature 0.10 \
  --dense-visibility-floor "$DENSE_VISIBILITY_FLOOR" \
  --occlusion-temperature "$OCCLUSION_TEMPERATURE" \
  --boundary-anchor-weight 2.0 \
  --boundary-neighbor-radius 48.0 \
  --boundary-depth-ratio 1.25 \
  "${temporal_track_args[@]}" \
  --seed "$SEED" \
  --device "$DEVICE"
