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

Three held-out scenes, one seed:

```text
baseline_long dense_score_clean:         0.28737
temporal_w050 dense_score_clean:         0.28003

baseline_long visible boundary AbsRel:   0.17985
temporal_w050 visible boundary AbsRel:   0.17306

baseline_long occluded boundary AbsRel:  0.30755
temporal_w050 occluded boundary AbsRel:  0.29904

baseline_long endpoint hit@5:            0.94098
temporal_w050 endpoint hit@5:            0.94556
```

The dense and primary boundary gains hold on 3/3 held-out scenes.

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

