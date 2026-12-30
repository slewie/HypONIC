# HAR · participant robustness protocol

[Results and decision](RESULTS.md) · [Per-panel comparisons](splits.csv)

Exploratory extension of the [pilot](../README.md) on the same UCI
training partition. Never open official test files. The pilot outcome
was known before this design. No new confirmatory claims or decision to
scale up. Keep the original result separate.

## Allocation

Use the sorted 21 training IDs. For each of two independent permutations
(seed [24005, wave], zero-based), arrange seven triples on a ring. Each
pair of consecutive triples is a six-person transfer panel. This gives
14 distinct panels with **four appearances per person**. Overlap is
intentional. The unit of reporting is a panel, never a row or a seed
treated as a new person. For each panel independently permute the other
15 twice ([24006, panel, version]) into three validation groups of five.
Redraw the second permutation from the same stream if it reuses a whole
five-person group. Also repeat the original outer split with a different inner assignment.
Reuse the archived original selections for the original assignment.

## Search and reporting

Use exactly the pilot model, metrics, center, controls, six common starts,
120 calls and sensitivity probes. Each of the 29 new searches of a whole
design sees only its own development participants. Freeze all selections
and logs to disk before running transfer diagnostics. First run one design
to check feasibility. Allow at most 30 minutes wall time for the local
search stage, including the first design. Project from the first design
with a factor of two for contention on six single-threaded workers.
Stop on invalid starts, incomplete runs, archive mismatch or failed checks.
No optional selection of panels or new hyperparameter tuning.

Report both the number of the 75 selected configurations that beat the
fixed center and medians for each method and dimension. Repeat the quality
parts of the original decision (including paired 50 vs 10 and balanced
accuracy). Do not use parallel timings for the original runtime gate.
Report both inner assignments separately and how often the sign changes.
Give panel medians and ranges, no independent-sample confidence intervals.

## Diagnostics fixed before new results

Compare every frozen choice to center using the **same choice** throughout.
Report raw squared loss differences (positive favors tuning) at four steps:

1. Original CV (equal folds, windows weighted equally inside a fold).
2. Same held-out predictions with equal weight per person.
3. Each of the same three models, still trained on ten people, evaluated
   on the six outer people. Average the three losses, not predictions.
4. Refit on 15 and evaluate on those same six people.

The differences telescope. Step 2 to 3 includes selection on the inner
people as well as a change of people. Compare the preset scalar penalty
1 (the original grid winner) and the frozen choices under the alternative
inner assignment to diagnose these effects. Refit once more on 15 while
keeping each 10-person scaler and PCA basis fixed to separate changing
coefficients from changing representation. Fit an intercept and use the
full projected Gram matrix here. Check that the direct solve reproduces
the original fit on the same ten people.

Check whether the direction is concentrated in specific participants,
whether pooled balanced accuracy gives the same ordering, and whether
more selection improves transfer for the nested first 10/30/60/120
proposals of Random. These diagnostics do not guide new selections.
Separate descriptive attribution from causal claims. No raw HAR rows
will be published.

## Reproduction and file conventions

Use the [original UCI archive and test dependencies](../README.md#data-boundary).
The first command regenerates the three summary CSVs from the committed
[frozen diagnostics](panels.json.gz) without fitting or raw data. The
remaining commands reproduce the selection, diagnostics, fresh tables
and post hoc scalar check. Use a new work directory for the selections.

```sh
python -m benchmarks.har.stability.summarize check
python -m benchmarks.har.stability.select uci.zip work
python -m benchmarks.har.stability.diagnose uci.zip work fresh.json.gz
python -m benchmarks.har.stability.summarize fresh --archive fresh.json.gz
python -m benchmarks.har.stability.shrinkage uci.zip fresh/shrinkage.csv
```

The scalar check verifies the two preset losses against the committed
measurements, independently of optimizer proposals. For each person,
energy is the mean squared projected feature divided by its training
variance, averaged over 100 PCs. The two score terms are defined in
[the post hoc analysis](RESULTS.md#participant-influence).

Panels 0–13 are the new panels. Panel 14 uses the original six people.
Inner assignments A and B have indices 0 and 1. `panels.json.gz` stores
the selection digest, full call count, sensitivities, chosen coordinates
and losses at each stage. The complete proposal logs stay in the local
work directory. The diagnostic archive contains no raw feature rows.

- [splits.csv](splits.csv) reports raw gains and counts over the 75
  selected configurations, plus normalized paired comparisons for the
  two candidates. The `quality_only` columns omit the time gate.
- [methods.csv](methods.csv) averages raw gains over starts for each
  method and reports balanced accuracy change in percentage points.
  Prefix columns use the first proposals of Random. The `All` row
  excludes prefixes, the fixed scalar 1 and the center.
- [participants.csv](participants.csv) gives per-person center loss
  and raw gains averaged over the 75 choices and for fixed penalty 1.
  The stages `people` and `full` refer to inner validation and transfer.
- [shrinkage.csv](shrinkage.csv) contains the additional scalar comparison.
  It uses one refit per outer panel since the fixed penalties do not
  depend on the inner grouping.

The recorded environment was Windows, Python 3.13.13, NumPy 2.5.5,
SciPy 1.18.1 and Optuna 5.1.0. Selection took 176 s (projection 246 s)
for 29 designs, 2,088 searches and 261,789 validation evaluations
including controls. Diagnostics took 100 s in the completed run.
This excludes a stopped diagnostic attempt during result assembly and
the later scalar check. The original measurements were left intact.
