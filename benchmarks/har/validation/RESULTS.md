# HAR validation strategies · decision

Follow-up completed on [day-ahead electricity forecasts](../../load/RESULTS.md).
The unchanged rule failed the independent screen.

[Protocol fixed before fitting](README.md) · [Measured comparisons](measurements.md) · [Panel results](panels.csv)

**Only Conservative qualified for further evaluation. Keep it experimental.**
It reduced harmful changes substantially on this workload. Its advantage
over keeping a known good setting was small, depended on the incumbent
and was sensitive to a single participant. The evidence supports testing
a refusal-to-switch option on a new workload before considering an API.
It does not support a new default.

## Four ways to choose

The reference is the fixed penalty 0.01. New panels use 14 new groups
of six drawn from the same 21 people. All scores below refer to transfer
after refitting on the other 15. Lower squared loss is better. A harmful
decision increases loss by more than 1%, a useful one reduces it by more
than 1%. Rates include decisions that keep the incumbent. We weight each
of seven tasks equally and then each panel equally.

| Rule | Loss | Gain vs keep | Balanced accuracy | Change | Harm | Useful |
|---|---:|---:|---:|---:|---:|---:|
| Always keep | 0.281826 | 0 | 89.576% | 0 | 0 | 0 |
| Grouped, 3 folds | 0.285638 | −1.593% | 89.125% | 98.0% | 49.8% | 19.7% |
| Repeated, 5 × 3 folds | 0.284595 | −1.227% | 89.272% | 95.1% | 39.8% | 22.3% |
| Leave one subject out | 0.284982 | −1.414% | 89.285% | 95.4% | 45.9% | 25.0% |
| Conservative, using Repeated | 0.281305 | +0.164% | 89.522% | 22.3% | 2.7% | 10.4% |

Gain is averaged after normalization within panels. Dividing the two
aggregate losses gives a slightly different number. Conservative beat
Grouped in 12/14 new panels and beat keeping the incumbent in 9/14. Its
mean advantage over Grouped was 1.757 percentage points. Against keeping
the incumbent its gains were +0.209% and +0.120% in the two new waves
and +0.120% across the 14 earlier panels. Balanced accuracy was 0.054
points below always keeping. There is no uniform improvement across
metrics or individuals.

Repeated and LOSO found useful changes more often than Conservative.
They also made many costly mistakes and both trailed the incumbent in
mean primary loss. More validation by itself did not solve the choice
problem here.

## What the fallback trades away

The following counts are unweighted. There are 518 paired decision
opportunities on the new panels (14 × 37, including six starts per
non-grid task). Repeated proposed 489 changes. Conservative accepted 101
of those and rejected 388, including **198 harmful and 65 useful**
changes. Of the 101 accepted, 16 were harmful, 36 useful and 49 within
the 1% band. The rule therefore missed 65 of 101 useful opportunities
and prevented 198 of 214 harmful changes.

The lower risk comes partly from switching less. Among changes alone,
the task-weighted harm rate was about 12.2% for Conservative and 41.9%
for Repeated. A post hoc diagnostic counted 320 proposals with enough
mean improvement and enough winning repeats but fewer than ten improving
people. The participant requirement was consequential on this sample.

## Why this is not ready to ship

- **Incumbent sensitivity.** Keeping the search unchanged but using
  penalty 1 as the reference for the decision changed Conservative's
  mean gain to −0.166%. The alternative incumbent was already on the
  grid. This diagnostic does not change the initial optimizer population.
- **Participant sensitivity.** In a post hoc breakdown, only eight
  people had positive mean changes in squared loss under Conservative
  (lower loss). Participant 14 gained 0.01190. Averaging over the other
  twenty with the exact same fitted models gives a small loss increase
  of 0.000048. The same check on earlier panels gives an increase of
  0.000152. No person was removed from the primary analysis.
- **Dependence.** People rotate across training and transfer groups.
  Starts, panels, and decision opportunities are correlated. The
  strategy was designed after observing instability in this dataset.
  No independent replication or significance claim is implied.
- **Scope.** The model and objective are fixed. The official HAR test
  partition remains closed. Results concern this choice of regularization
  and do not establish the right thresholds for other domains.

## Cost

Per 120-candidate run, Grouped uses 360 fold evaluations. Each of the
other methods uses 1,800, with no second search for Conservative. LOSO
trains on 14 people per fold instead of ten. Fold transformations and
quadratic score matrices are cached. Across panels, median fold preparation
took 2.15 s for Grouped, 10.94 s for Repeated and 14.49 s for LOSO.
Median search times were 0.030, 0.072 and 0.072 s respectively. These
are measurements under concurrent execution, excluding diagnostics,
direct winner checks and final refitting. They are not per-user latency
estimates. Checking the fallback requires individual validation errors
for the incumbent and winner, available from the same predictions.

At an equal 360 fold evaluations for Random, Grouped gets 120 candidates,
the others the first 24. Conservative's gain was essentially zero
(+0.00019%) and it switched in 7.1% of cases. The other three rules
lost 1.76–2.88% relative to keeping the incumbent. This comparison
does not match training rows or wall time.

The study took 247.9 s for search and 61.0 s for trace checks and
transfer, plus offline analysis. It used 363,636 proposal evaluations
(3,999,996 proposal-fold scores) over 28 panels and 3,045 distinct
panel/configuration transfer checks. Counts exclude direct algebra
checks. All 518 Grouped winners from earlier panels matched the prior
study on the shared tasks, and their transfer losses agreed to 1e-12.

## Recommended next test

Try a benchmark-only example on a separate owner-supplied workload with
a real incumbent, a per-change cost and a known grouping unit. Retain
the no-search option. Decide the loss threshold and allowable risk
before observing outcomes. Compare the rule against both ordinary
validation and simply keeping the incumbent. Only consider an opt-in
interface if the reduction in bad switches pays for extra validation
and lost opportunities on independent data.
