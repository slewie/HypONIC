# HAR validation strategies · prespecified comparison

[Decision and limitations](RESULTS.md) · [Results and diagnostics](measurements.md)

This exploratory study follows [the split diagnostics](../stability/RESULTS.md).
The [model, loss, archive, attribution and train-only boundary](../README.md)
are unchanged. We have already seen all 21 development people. No official
test data, other datasets, publishing or changes to the library.

## Design

Primary panels 14–27 are two new ring permutations of the 21 sorted IDs
(seed [24005, wave] for waves 2 and 4). Seed 3 repeated a whole panel
from seed 2 and was discarded before fitting. Each consecutive pair of triples
forms a six-person outer group. Panels 0–13 repeat the earlier outer groups
and are reported separately. Each person appears four times per panel set.
For each of the 28 panels use five distinct three-fold assignments of the
other 15 people (seeds [24006, panel, repeat], zero based, redraw any
assignment sharing a whole fold with a previous one). The first two match
the earlier A/B assignments where available. Overlapping panels and the
six starts do not provide independent replicates. No significance claims.

1. **Grouped** uses the first assignment as in the pilot. Average the three
   fold means, weighting windows equally within each fold.
2. **Repeated** averages all five assignment scores (15 fits per trial).
3. **LOSO** leaves out each of the 15 people once, training on 14. Average
   losses with equal person weights.
4. **Conservative** takes the Repeated winner. Replace the incumbent only
   if average CV loss falls by at least 1% of incumbent CV loss, at least
   10 of 15 people strictly improve in their own mean out-of-fold loss
   across repeats, and at least four of five assignment scores improve.
   Otherwise return the incumbent. No extra search or use of outer scores.
   This is a practical heuristic, not a statistical guarantee.

Compare with keeping the common penalty 0.01 (center). Use the same
one-penalty nine-point grid and the same six starts, default Random,
ACO and GWO settings as the original pilot in 10 and 50 dimensions.
The first minimum wins. Random sees the same 120 configurations in the
same order for every strategy. Adaptive solvers receive each strategy's
feedback in batches of ten and can diverge after shared initialization.
The fourth rule reuses Repeated's trace. All evaluations, even duplicates,
count. Use a fold-specific quadratic form for exact validation score
calculation. Check against direct predictions on the first batch and
winners. Fold transforms use only the fitting people.

Freeze all choices and out-of-fold diagnostics for every panel before
transfer. Fit once per distinct frozen configuration on all 15, using
the same final PCA and scaler for all methods, then score the same six
outer people. No feedback or reselection. Store the complete validation
traces locally and include digests, selected points, inner evidence and
per-person transfer measurements in the study archive.

## Endpoints and decision

Primary loss is mean per-person sum of squared class errors per window.
Report relative gain 100 × (center − selected)/center for each panel,
positive favors changing, plus absolute losses and pooled balanced
accuracy. Harm means a loss increase over 1% of center loss. A useful
change reduces loss by over 1%. Include retained defaults in all rates.
Within each panel average the six starts first, then weight the seven
tasks equally (grid, three solvers × two dimensions). Average panels
equally. Also report raw counts and panel ranges.

A candidate for **further product evaluation** must satisfy all of the
following on the 14 new panels. This is a screening rule, not approval
to implement an API.

- Mean gain at least one percentage point above Grouped, positive vs
  always keeping center, and positive vs Grouped in each new wave.
- At least 25% relative reduction in harm frequency vs Grouped.
- Mean balanced accuracy within 0.5 percentage points or better vs both
  Grouped and center.
- Report whether the direction repeats on panels 0–13. A reversal there
  blocks recommending adoption. No positive product recommendation
  based solely on a screen on these same 21 people.

Diagnostics: count prevented harmful and rejected useful changes vs
Repeated on identical proposals. Re-evaluate the **decision only** with
a second constant incumbent of 1, using the grid's evaluation for its
inner score, without changing the search space. Also contrast Random's
first 24 proposals under the 15-fit rules against 120 with Grouped
(360 fold evaluations apiece). This matches fit counts, not time or
training rows. Report the exact cost multipliers and measured component
times. Time includes preprocessing, solvers and verification, with shared
work accounted separately. Only a proposal for a follow-up can come
from these secondary analyses.

## Execution

Run one design first. Project the whole selection phase with a 2×
contention margin over five further batches on six single-threaded CPU
workers. Stop if projected or measured time exceeds 1,800 seconds.
Allow a separate 10 minutes for refits and verification. Stop on invalid
inputs, incomplete searches or inconsistent checks. No optional selection
of splits. Do not use parallel timings as production latency estimates.

## Reproduction

From the project root with the test dependencies installed, regenerate
the summaries from the [stored evidence](validation.json.gz) offline.
The last three commands repeat data collection from the unmodified
[UCI download](../README.md#data-boundary) in a new directory.

```sh
python -m benchmarks.har.validation.report check
python -m pytest -q tests/test_har_validation.py
python -m benchmarks.har.validation.select uci.zip work
python -m benchmarks.har.validation.transfer uci.zip work fresh.json.gz
python -m benchmarks.har.validation.report fresh --data fresh.json.gz
```

Protocol commit ba8d94a, selection code 639e055. Windows, Python 3.13.13,
NumPy 2.5.5 and SciPy 1.18.1. Seeded proposals may change under different
numerical libraries. The selection phase writes full compressed traces
and a manifest to the local work directory. Transfer verifies their
SHA-256 digests, winners, budgets, assignments and paired proposals
before opening the outer rows for evaluation. The committed summary
archive contains the selection records, trace digests and transfer
metrics. The report checks internal consistency without the raw traces.

In panels.csv, `main` uses the fixed penalty 0.01, `alternate` uses 1
for the incumbent decision and `matched` uses equal fold counts for
Random. Change, harm and useful are fractions. Gain and accuracy are
percentages. Panel numbers 14–27 are primary. The per-person influence
calculation in measurements.md is a post hoc sensitivity check.
