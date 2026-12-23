# Compact Result Summary

## Balanced Within-Scene Protocol

Three scenes, three seeds, valid test manifests:

```text
baseline_long dense_score_clean:         0.28926
old validated w050 dense_score_clean:    0.28412
final tracked_w075 dense_score_clean:    0.28061

baseline_long visible boundary AbsRel:   0.17913
old validated w050 visible boundary:     0.17486
final tracked_w075 visible boundary:     0.17157

baseline_long occluded boundary AbsRel:  0.27119
old validated w050 occluded boundary:    0.26605
final tracked_w075 occluded boundary:    0.26170

baseline_long endpoint hit@5:            0.95231
old validated w050 endpoint hit@5:       0.95838
final tracked_w075 endpoint hit@5:       0.96074
```

`tracked_w075` is the final pair-only dense method. `ace02`/`ace00`
remain endpoint-median specialists.

## Clean Cross-Scene LOSO3 Screen

Three held-out scenes, two seeds, six held-out fold-seed pairs:

```text
baseline_long dense_score_clean:         0.28548
old validated w050 dense_score_clean:    0.27984
final tracked_w075 dense_score_clean:    0.27736

baseline_long visible boundary AbsRel:   0.17797
old validated w050 visible boundary:     0.17289
final tracked_w075 visible boundary:     0.17037

baseline_long occluded boundary AbsRel:  0.30561
old validated w050 occluded boundary:    0.29892
final tracked_w075 occluded boundary:    0.29543

baseline_long endpoint hit@5:            0.94559
old validated w050 endpoint hit@5:       0.95024
final tracked_w075 endpoint hit@5:       0.94986
```

`tracked_w075` beats baseline on dense, scaled, smooth, all boundary
AbsRel, and texture-leak metrics in 6/6 held-out pairs. It beats old
validated `w050` on primary dense and boundary AbsRel in 5/6 pairs.

## Unvalidated Hint Isolation

Seed `20261219`, balanced within-scene valid test:

```text
baseline_long dense:       0.28547
validated hints dense:     0.28101
unvalidated hints dense:   0.27998

baseline_long occluded:    0.26829
validated hints occluded:  0.26261
unvalidated hints occluded:0.26149
```

Sparse stereo hints drive the gain; cross-frame PnP/cycle validation
does not provide measurable additional value in this protocol.

## Static Random Hint Control

Seed `20261219`, balanced within-scene valid test:

```text
baseline_long dense:      0.28547
static random hints dense:0.28161
tracked hints dense:      0.27998

baseline_long occluded:   0.26829
static random occluded:   0.26193
tracked hints occluded:   0.26149
```

Sparse stereo geometry supplies the main gain. Trackability selection
adds a small consistent increment in three scenes and is pending
multi-seed replication.

The simplified unvalidated arm was replicated on all three seeds:

```text
baseline dense:       0.28926
validated dense:      0.28412
unvalidated dense:    0.28373

baseline occluded:    0.27119
validated occluded:   0.26605
unvalidated occluded: 0.26478
```

At weight `0.50`, unvalidated beats baseline on all primary metrics in
9/9 pairs but remains weaker than validated on texture leak, AUROC,
and endpoint hit@5. Increasing the same unvalidated objective to
weight `0.75` removes that tradeoff and becomes the final
`tracked_w075` method.

## Frozen Cross-Line Audit

```text
raw ace02 SIFT endpoint median:          1.987 px
P8 SIFT endpoint median:                 4.553 px

raw ace02 projectable AbsRel:            0.1764
P8 projectable AbsRel:                   0.1099
```

The raw line is much stronger on sparse endpoint geometry and much
weaker on dense boundary depth. Output fusion fails for both metric
families.

