# HAR validation measurements

Equal weight per search task, then per panel. Gains in percent of incumbent loss.
Change, harm and useful rates include all decisions. Accuracy is pooled balanced accuracy.
Panel range shows mean gain per panel, in percent.

## New panels

| Strategy | Loss | Gain | Panel range | Accuracy | Change | Harm | Useful |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grouped | 0.285638 | -1.593% | -7.79 to +2.29 | 89.125% | 98.0% | 49.8% | 19.7% |
| Repeated | 0.284595 | -1.227% | -7.28 to +1.44 | 89.272% | 95.1% | 39.8% | 22.3% |
| LOSO | 0.284982 | -1.414% | -8.11 to +1.79 | 89.285% | 95.4% | 45.9% | 25.0% |
| Conservative | 0.281305 | +0.164% | -0.25 to +0.80 | 89.522% | 22.3% | 2.7% | 10.4% |

## Previous panels

| Strategy | Loss | Gain | Panel range | Accuracy | Change | Harm | Useful |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grouped | 0.281373 | -1.947% | -8.77 to +2.83 | 89.377% | 96.1% | 49.0% | 23.8% |
| Repeated | 0.279516 | -1.270% | -6.84 to +4.52 | 89.546% | 93.9% | 45.6% | 21.4% |
| LOSO | 0.280152 | -1.484% | -7.94 to +2.38 | 89.599% | 94.9% | 44.7% | 23.0% |
| Conservative | 0.276428 | +0.120% | -0.49 to +0.67 | 89.800% | 21.9% | 3.2% | 8.3% |

## New panels, incumbent 1

| Strategy | Loss | Gain | Panel range | Accuracy | Change | Harm | Useful |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grouped | 0.285638 | -1.244% | -7.81 to +6.16 | 89.125% | 90.8% | 41.8% | 30.4% |
| Repeated | 0.284595 | -0.883% | -7.98 to +3.76 | 89.272% | 91.8% | 38.9% | 39.6% |
| LOSO | 0.284982 | -1.056% | -8.15 to +3.31 | 89.285% | 94.9% | 41.5% | 34.9% |
| Conservative | 0.282214 | -0.166% | -2.56 to +1.10 | 88.705% | 13.3% | 6.3% | 6.1% |

## New panels, Random at 360 fold evaluations

| Strategy | Loss | Gain | Panel range | Accuracy | Change | Harm | Useful |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grouped | 0.289225 | -2.883% | -10.38 to +0.54 | 89.073% | 92.9% | 60.1% | 9.5% |
| Repeated | 0.286205 | -1.762% | -9.14 to +0.06 | 89.302% | 64.3% | 38.1% | 7.1% |
| LOSO | 0.286057 | -1.764% | -8.92 to +0.23 | 89.284% | 64.3% | 39.3% | 5.4% |
| Conservative | 0.281834 | +0.000% | -0.43 to +0.12 | 89.561% | 7.1% | 1.8% | 2.4% |

## Product screen

| Strategy | vs Grouped | vs center | Both waves | Harm | Accuracy | Previous panels |
|---|---|---|---|---|---|---|
| Repeated | Fail | Fail | Fail | Fail | Pass | Pass |
| LOSO | Fail | Fail | Fail | Fail | Pass | Pass |
| Conservative | Pass | Pass | Pass | Pass | Pass | Pass |

## Changes on the 518 new-panel decisions

Counts below are unweighted. Only conservative rejections of changes proposed by Repeated are classified.

- main: 388 rejected, 198 harmful and 65 useful.
- alternate: 437 rejected, 182 harmful and 182 useful.

## Component times

Medians in seconds across all panels. Search excludes diagnostics and final refit.
Conservative reuses Repeated plus the participant check.

| Strategy | Fold preparation | One 120-call search |
|---|---:|---:|
| Grouped | 2.149 | 0.0304 |
| Repeated | 10.938 | 0.0722 |
| LOSO | 14.488 | 0.0725 |

## Post hoc participant influence

Absolute center minus conservative loss per person, averaged across four panels and seven tasks.
Other participants excludes only the indicated person from the final mean, with no refitting.

| Person | New | Other participants (new) | Previous | Other participants (previous) |
|---:|---:|---:|---:|---:|
| 1 | -0.0000619 | +0.0005504 | -0.0005635 | +0.0004211 |
| 3 | -0.0005525 | +0.0005749 | -0.0008969 | +0.0004378 |
| 5 | +0.0018208 | +0.0004563 | +0.0003173 | +0.0003771 |
| 6 | +0.0011049 | +0.0004921 | -0.0013837 | +0.0004621 |
| 7 | -0.0001363 | +0.0005541 | +0.0006381 | +0.0003611 |
| 8 | -0.0000172 | +0.0005482 | +0.0001477 | +0.0003856 |
| 11 | -0.0033767 | +0.0007161 | -0.0015585 | +0.0004709 |
| 14 | +0.0118958 | -0.0000475 | +0.0108919 | -0.0001516 |
| 15 | -0.0003157 | +0.0005631 | -0.0004222 | +0.0004141 |
| 16 | +0.0012527 | +0.0004847 | +0.0003394 | +0.0003760 |
| 17 | -0.0001277 | +0.0005537 | -0.0004437 | +0.0004151 |
| 19 | +0.0020288 | +0.0004459 | -0.0004564 | +0.0004158 |
| 21 | +0.0001411 | +0.0005403 | -0.0001689 | +0.0004014 |
| 22 | -0.0003179 | +0.0005632 | -0.0001951 | +0.0004027 |
| 23 | +0.0004515 | +0.0005247 | +0.0029612 | +0.0002449 |
| 25 | -0.0013719 | +0.0006159 | -0.0017464 | +0.0004803 |
| 26 | -0.0002515 | +0.0005599 | -0.0002735 | +0.0004066 |
| 27 | -0.0000124 | +0.0005479 | +0.0003070 | +0.0003776 |
| 28 | +0.0007700 | +0.0005088 | +0.0008184 | +0.0003520 |
| 29 | -0.0016696 | +0.0006308 | -0.0002211 | +0.0004040 |
| 30 | -0.0003080 | +0.0005627 | -0.0002319 | +0.0004045 |
