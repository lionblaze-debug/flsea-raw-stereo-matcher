# Reproducibility Notes

## 1. Environment

Install:

```bash
python -m pip install -r requirements.txt
```

Set paths from `configs/paths.env.example`. Cluster scripts preserve
historical Slurm account and `$HOME/project/ARC-Depth` assumptions;
edit those values before running on another system.

## 2. Required External Assets

1. FLSea raw LFT/RGT images and depth.
2. Calibration file `calibration/dive1_2025_recalc.yaml`.
3. Protocol manifests under
   `manifests_protocols/within3_temporal/`.
4. The clean valid evaluation manifests.

## 3. Stage1 Training

```bash
bash scripts/train_raw_within3_balanced_stage1_cpu_hpc.sbatch 20261219
```

The script accepts a seed argument. The original balanced study uses
seeds `20261219`, `20261220`, and `20261221`.

## 4. Continuation Arms

```bash
bash scripts/train_raw_within3_balanced_continue_cpu_hpc.sbatch ace02 20261219
```

Supported arms in the original script:

```text
baseline
ace02
ce1_photo
mid
vis_mild
vis_sharp
```

Each arm continues from the matching seed's stage1 checkpoint.

## 5. Evaluation

```bash
bash scripts/eval_raw_within3_test_cpu_hpc.sbatch \
  ace02 20261219 within3_balanced_20261221 \
  test_eval_valid.jsonl eval_test_valid
```

Summarizers:

```text
scripts/summarize_within3_eval.py
scripts/summarize_within3_fusion.py
scripts/summarize_within3_pareto.py
```

## 6. Visibility And Cross-Line Audits

```text
scripts/audit_within3_cycle_visibility.py
scripts/audit_crossline_complementarity.py
scripts/audit_bidirectional_visibility.py
scripts/audit_stereo_visibility_boundary.py
```

The cross-line audit also needs frozen old HUPF/P8/AGDD checkpoints.
Checkpoint paths are documented in
`docs/CROSSLINE_COMPLEMENTARITY_20261221.md`.

## 7. Checkpoints

Weights are not included. Historical balanced run layout:

```text
runs/RAW_WITHIN3/within3_balanced_20261221/
  stage1/seed<seed>/best.pt
  <arm>/seed<seed>/best.pt
```

The evaluation input is the filtered `test_eval_valid.jsonl` manifest,
not the original manifest with invalid canyon2 frames.

