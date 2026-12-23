# Compact Result Summary

## Balanced Within-Scene Protocol

Three scenes, three seeds, valid test manifests:

```text
baseline dense_score_clean:              0.29358
ace02 dense_score_clean:                 0.29741
temporal_w050 dense_score_clean:         0.28412

baseline visible boundary AbsRel:        0.18335
ace02 visible boundary AbsRel:           0.18703
temporal_w050 visible boundary AbsRel:   0.17486

baseline occluded boundary AbsRel:       0.28241
ace02 occluded boundary AbsRel:          0.27610
temporal_w050 occluded boundary AbsRel:  0.26605

baseline endpoint median:                2.14984 px
ace02 endpoint median:                   1.96412 px
temporal_w050 endpoint median:           2.14428 px
```

`temporal_w050` is the final pair-only dense method. `ace02` remains
the endpoint-median specialist.

## Clean Cross-Scene LOSO3 Screen

Three held-out scenes, two seeds, six held-out fold-seed pairs:

```text
baseline_long dense_score_clean:         0.28548
temporal_w050 dense_score_clean:         0.27984

baseline_long visible boundary AbsRel:   0.17797
temporal_w050 visible boundary AbsRel:   0.17289

baseline_long occluded boundary AbsRel:  0.30561
temporal_w050 occluded boundary AbsRel:  0.29892

baseline_long endpoint hit@5:            0.94559
temporal_w050 endpoint hit@5:            0.95024
```

The dense and primary boundary gains hold on 6/6 held-out pairs.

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

