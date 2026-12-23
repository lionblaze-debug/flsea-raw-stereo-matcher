# Bilateral Hint Gap - 2026-12-23

## Right Hint Audit

Right-view trackable hints were built at `360 x 640` from calibrated
right stereo anchors and right-neighbor SIFT matches:

- 4,093/4,513 frames produced hints;
- 4,004 frames have at least 8 points;
- actual seed-19 raw-stereo training coverage is 240/240 frames and
  47,825 right points versus 63,016 left points;
- RGT GT audit median Spearman is 0.96056;
- RGT GT audit median affine AbsRel is 0.02588.

The right hints are reliable enough to test.

## Budget-Matched Results

Seed `20261219`, balanced within-scene valid test:

| Arm | Dense | Visible boundary | Occluded boundary | AUROC | Texture leak | Endpoint hit@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| left `w025` | 0.28297 | 0.17400 | 0.26504 | 0.56411 | 1.26351 | 0.95716 |
| left `w050` | **0.27998** | **0.17119** | **0.26149** | **0.56483** | **1.26253** | **0.95933** |
| left `w025` + right `w025` | 0.28219 | 0.17319 | 0.26413 | 0.56399 | 1.26461 | 0.95779 |
| left `w075` | **0.27800** | **0.16934** | **0.25899** | **0.56533** | **1.26072** | **0.96028** |
| left `w050` + right `w025` | 0.27976 | 0.17092 | 0.26122 | 0.56463 | 1.26300 | 0.95959 |

## Interpretation

1. Right hints add a modest improvement over left `w025`:
   bilateral improves dense by `-0.00078` and occluded boundary by
   `-0.00091`.
2. At fixed total hint weight `0.75`, `left 0.75` beats
   `left 0.50 + right 0.25` on dense, all boundary AbsRel metrics,
   AUROC, texture leak, and endpoint hit@5.
3. At fixed total hint weight `0.50`, `left 0.50` beats the 50/50
   bilateral split.
4. Therefore right hints are valid but lower-value per unit weight;
   bilateral supervision is not the best use of the hint budget and
   is excluded from the final method.
