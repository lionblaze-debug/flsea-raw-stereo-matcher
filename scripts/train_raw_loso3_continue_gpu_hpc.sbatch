#!/usr/bin/env bash
#SBATCH --job-name=raw_loso3_cont
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=raw_loso3_cont-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$ARC_DEPTH_ROOT"

ARM="${1:?arm required: baseline_long or temporal_w050}"
FOLD="${2:?fold required}"
SEED="${3:-20261219}"
PROTOCOL="$ARC_DEPTH_ROOT/manifests_protocols/loso3_folds/fold${FOLD}"
STAGE1="$ARC_DEPTH_ROOT/runs/RAW_LOSO3_20261222/stage1/fold${FOLD}/seed${SEED}/best.pt"
OUT="$ARC_DEPTH_ROOT/runs/RAW_LOSO3_20261222/${ARM}/fold${FOLD}/seed${SEED}"
TRACK_ROOT="$ARC_DEPTH_ROOT/sparse_anchors/P8_TEMPORAL_TRACKS_FIXED"
mkdir -p "$OUT"

temporal_args=()
if [[ "$ARM" == "temporal_w050" ]]; then
  temporal_args+=(
    --temporal-track-root "$TRACK_ROOT"
    --temporal-track-weight 0.50
    --temporal-track-mode real
    --temporal-track-warmup-steps 100
    --temporal-track-ramp-steps 200
    --temporal-track-min-points 8
  )
elif [[ "$ARM" != "baseline_long" ]]; then
  echo "unknown arm: $ARM" >&2
  exit 2
fi

python -u scripts/train_raw_separate_stereo_matcher.py \
  --root "$ARC_DEPTH_DATA" \
  --project-root "$ARC_DEPTH_ROOT" \
  --fold-root "$PROTOCOL" \
  --fold "$FOLD" \
  --out "$OUT" \
  --init-checkpoint "$STAGE1" \
  --height 360 \
  --width 640 \
  --train-frames 256 \
  --val-frames 32 \
  --balanced-train-sampling \
  --balanced-val-sampling \
  --val-manifest-name val_eval_valid.jsonl \
  --max-points 256 \
  --batch-size 2 \
  --epochs 20 \
  --max-steps 1000 \
  --lr 1e-4 \
  --eval-every 100 \
  --input-mode rgb \
  --anchor-weight 1.0 \
  --anchor-ce-ratio 1.0 \
  --anchor-log-depth-ratio 0.5 \
  --photo-weight 0.10 \
  --census-weight 0.05 \
  --lr-consistency-weight 0.05 \
  --smooth-weight 0.005 \
  --contrastive-weight 0.05 \
  --contrastive-temperature 0.10 \
  --dense-visibility-floor 0.20 \
  --occlusion-temperature 0.25 \
  --boundary-anchor-weight 2.0 \
  --boundary-neighbor-radius 48.0 \
  --boundary-depth-ratio 1.25 \
  "${temporal_args[@]}" \
  --seed "$SEED" \
  --device cuda

