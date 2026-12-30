# HAR pilot · frozen design

[Pilot decision and reproduction](RESULTS.md) · [Measured values](data/measurements.md)

Test whether the advantage of ACO or GWO over batched multivariate TPE
increases from 10 to 50 tunable penalties on the same task. This is a
screen for further work, with six paired starts on one development split.
No confirmatory tests or general claims across tasks.

## Data boundary

Reyes-Ortiz, Anguita, Ghio, Oneto & Parra (2013),
[Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K),
UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Original archive](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip),
SHA-256 `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`.
Use only the 7,352 training rows with 561 features in original order.
No official test file is opened. Do not redistribute raw data.

Sorted unique training IDs permuted with NumPy default_rng(24001) give
three validation groups and one transfer group, in order.

| Group | People |
|---|---|
| A | 30 1 22 27 16 |
| B | 14 3 19 7 21 |
| C | 26 5 28 6 23 |
| Transfer | 8 15 29 11 25 17 |

For each fold fit on two groups and validate on the other. Parse only
development feature and label rows until all choices and traces are
committed to disk with a checksum. Refit frozen choices on all 15, then
score the six unseen people once. Never feed their measurements back.

## Objective and controls

Standardize using training means and population deviations, take the first
100 PCs in descending variance order by full SVD without whitening, and
center six one-hot targets. For projected training matrix Z and centered
targets Y, coefficient row j is (Z_jᵀY/n)/(Z_jᵀZ_j/n + λ_group(j)).
Add training label means to predictions. Use consecutive groups of 10 or
2 PCs. Repeat each 10D coordinate five times for an identical 50D fit.
Check against direct solves and finite differences before search.

Use log10 λ = −2 + 4x on [−1,1]. Minimize the sample mean of summed
squared class residuals, equally weighting the three fold means. Transfer
loss is the equal mean of per-person means. Balanced accuracy is the
mean recall over six classes on pooled transfer predictions (argmax).
Record each person's results. Select the earliest validation minimum.

* Shared center and nine uniform points. Pair indices 0–5, 50D draws from
  default_rng([24002, pair]), take columns 0,5,...,45 for 10D. Use separate
  streams for subsequent proposals. Rotate method order across pairs and
  alternate the order of dimensions.
* ACO, GWO, Random (HypONIC defaults), Optuna multivariate TPE with constant
  liar, coordinate Local and SciPy DE (best1bin, deferred, no polish).
  Use the applied v2 Local and TPE rules. Ten points per round, including
  the first ten in 120 calls. Charge repeats. Halt on incomplete search,
  invalid outputs or accounting mismatch. Preserve partial logs.
* One common penalty on the integer log10 grid −6 through 2 and its center
  (already in grid). Separately measure analytic L-BFGS-B from the center
  in both dimensions, up to 120 joint function/gradient calls each. Keep
  the best evaluated point. Derivatives supply extra information.
* For sensitivity take zero and three independent uniform 50D vectors
  from default_rng(24003). Move one axis by 0.1 toward zero (positive
  direction at zero). Max absolute fold-averaged loss change across bases,
  divided by center CV loss, must reach 0.01% on at least 25 axes. Top five
  may account for at most 80% of total change. Report all outcomes even if
  this diagnostic fails.

## Decision fixed before measurements

For each candidate, paired start and dimension d, let G(d) be the TPE
transfer loss minus the candidate loss divided by the fixed center loss
(i.e. normalize the difference). D = G(50) − G(10). Require **all** of:

1. Complete valid design, sensitivity and time limits met.
2. G(50) > 1% and D > 0.5 percentage points together on at least 4/6 starts.
3. Median paired 50D improvement at least 1% of center loss against both
   its own 10D version and the selected one-penalty grid model.
4. Median 50D balanced accuracy no more than 0.5 percentage points below
   the grid model.
5. The 50D candidate is not strictly worse on both median transfer loss
   and median standalone time than 50D L-BFGS-B. Include shared setup,
   solver, logging and refit/check cost. Also report the 10D control.

A pass warrants discussion of a second dataset only. Zero center loss
ends the experiment. No changing thresholds after the pilot.

## Limits

One CPU process with numerical threads limited to one. Cap at 1,800 s
from local archive read through checks, including preparation and logs.
After the first pair of both dimensions for all methods, project 1.5 ×
(setup and controls + six times block time + allowance for transfer).
Use at least 60 s or twice setup for transfer, whichever is greater.
Stop if the forecast exceeds the cap. At most 8,640 black-box calls,
204 sensitivity probes, nine grid points and 240 derivative evaluations,
each over three folds, plus 76 transfer checks. Algebra checks on training
subsets are timed separately from objective calls. No GPU or paid compute.
