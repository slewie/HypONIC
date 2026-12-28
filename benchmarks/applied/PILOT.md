# Reproducing the development pilot

This page records **v1**. See [v2 and the revised decision rule](V2.md).
Check out 86ab6f9 to repeat the original measurement with training. The
current pilot driver collects v2 only. The archived reports still replay.

[Decision and cost tables](data/results.md) · [Frozen protocol](README.md) ·
[Environment and checksums](data/environment.json) · [Sensitivity table](data/sensitivity.csv)

## Decision

The design passes the planning rules at **96 new paired starts per task**.
The estimated elapsed cost is 206.9 minutes on digits and 33.8 on diabetes
including reserve. That covers up to 106,560 search calls, 319,692 fold fits
including controls and 1,732 refits. Keep the 240 and 60 minute caps respectively.
Use `schedule(task, 96, pilot=False)` for the balanced order, and the first
12 seeds of each schedule for the additional panels. No main runs were made.

**Recommendation — defer the main run unless bounding a small advantage is
itself valuable.** Across 24 pilot pairs neither candidate gained or lost as
much as the prespecified useful reduction against TPE. On digits each had
three ties in six pairs. The largest absolute gap was one error on 288 cases
(0.347 percentage points), below the 0.556 point threshold. The manual setting
and both solvers had the same median loss as TPE. On diabetes search helped
relative to the manual control, but even the largest absolute paired gap
versus TPE was only 0.739 RMSE for ACO and 0.514 for GWO. Each lost four of
six pairs. These are exploratory observations on one small split. Equality
and superiority both remain unproven.

The 96-start requirement comes from the digits tie rate. With half the pairs
tied and a hypothetical 75% win probability among the rest, the chance of
passing the strictest Holm cutoff is 66.44% at 72 and 82.69% at 96. This
assumption is a sensitivity target, not a forecast of either solver's wins.

## Commands

Use the repository root and a fresh Python 3.13 environment. The recorded
versions are pinned below for trajectory comparisons across runs.

~~~sh
python -m pip install ".[test]" numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0 optuna==5.1.0 threadpoolctl==3.8.0 numexpr==2.14.2
python -m benchmarks.applied.report benchmarks/applied/data build/applied-replay
python -m benchmarks.applied.audit benchmarks/applied/data
python -m pytest -q tests/test_applied_protocol.py tests/test_applied_objectives.py tests/test_applied_adapters.py tests/test_applied_pilot.py tests/test_applied_review.py
~~~

Replay verifies the saved splits against local scikit-learn data. It checks
journal hashes, starts, feedback counts, timings, fold totals, paired IDs and
the frozen choices before recomputing the estimates. The audit command also
replays all six optimizers against recorded scores and checks every proposal
in the pinned environment. Neither command fits models.
The tests also exercise real estimators on development data and small synthetic
objectives. The manifest records the parent revision for the measurement and
the normalized source hashes including the pilot driver added in the results
commit. Timing is specific to the machine and other activity during measurement.

To **repeat the pilot** with training, choose a new output directory. Both
tasks run serially. Partial journals remain if execution stops. No command
here launches the main experiment or scores the reserved test set.

~~~sh
python -m benchmarks.applied.pilot build/applied-new
python -m benchmarks.applied.report build/applied-new build/applied-new
~~~

The journals contain one JSON array per event. Each split records the training
rows and the validation IDs in original row coordinates. The training indices
for each fold are the remaining rows of that panel in panel order. A start
event identifies the method and seed. Each call includes its physical parameters,
successful earlier feedback count, time and attempted folds. The end event
records the selected call ID and elapsed search time. The frozen event lists
every selection before transfer. Calibration uses defaults and manual settings
on full development only.

In the sensitivity CSV, effect is in multiples of the useful reduction, extra
is the fraction of forced ties, and sd is in loss units. The exact column
assumes a 75% conditional win rate at the observed fraction of ties. The
simulation columns give the fractions of samples rejecting at the first Holm
cutoff (reject), meeting the interval width target (precise), and both rejecting
and clearing the practical threshold with the lower bound (useful). Only the
prespecified rows in the protocol determine eligibility. Six paired starts
provide uncertain scale and tie estimates. The scenarios cannot establish
statistical superiority of any solver.
