# HAR · participant robustness protocol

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
