# External Data Layout

The repository does not redistribute FLSea or generated artifacts.

Expected external locations:

```text
FLSea/
  calibration/
    dive1_2025_recalc.yaml
  <scene>/
    imgs/
      LFT/
      RGT/
    depth/
    depth_right/

manifests_protocols/
  within3_temporal/
    train_triplets.jsonl
    val_eval_valid.jsonl
    test_eval_valid.jsonl
```

Every training/evaluation sample uses the synchronized left and right
raw RGB pair at the same timestamp. The training script derives raw
right-image paths and right-depth paths from the manifest record.

The clean three-scene protocol uses `canyon1`, `canyon2`, and
`rock_garden2`; `rock_garden1` is excluded. GT depth is used only for
offline diagnostics and evaluation, never as a training label.

Manifest filtering utilities:

```text
scripts/filter_eval_manifest_by_depth_validity.py
```

