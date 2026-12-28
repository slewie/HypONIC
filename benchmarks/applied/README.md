# Applied CPU comparison · protocol v1

The pilot uses development data only. The confirmatory study requires a separate
decision. This experiment does not change HypONIC defaults or the Study API.
Use the checkout and its test extras. Pin the measurement environment in the
run manifest. The executable design is in [protocol.py](protocol.py).

## Estimand and controls

For each of two tasks compare **ACO and GWO separately to batched Optuna TPE**
at 60 calls. Lower is better. The primary outcome is final test loss after one
refit of the first validation minimum. Report TPE loss minus candidate loss.
Validation improvement is a separate search diagnostic. Starts measure variation
conditional on one fixed split, with no inference across new datasets.

| Task | Model | Loss | log10 C, gamma, epsilon | Manual | Useful reduction |
|---|---|---|---|---|---|
| digits | RBF SVC | Error rate | [-1,3], [-4,-1] | 10, 1/64 | 2 errors in 360 |
| diabetes | RBF SVR | RMSE | [-1,3], [-4,0], [-2,1] | 100, 0.1, 1 | 1 target unit |

Also score library defaults including gamma=scale. Use each control once per
task and split, outside search. Gamma brackets inverse feature count after
standardization. The C range includes the default and weaker regularization.
Epsilon spans the default and larger residual tolerances on the original scale.
The thresholds are study assumptions, chosen before measurement. One classification
error is the smallest observable step. Require two for practical interest.
For regression require a whole unit on the original scale.

Use scikit-learn's bundled digits and raw diabetes (scaled=False).
Reserve 20% once with the task seed. During the pilot reserve another 20% of
development for a transfer check with seed + 1. Stratify digits throughout.
Use shuffled three-fold CV with seed + 2 on the remaining pilot data or + 3 on
full development. Fit a new StandardScaler and estimator inside each fold.
Pool errors or squared residuals by validation sample before division and
square root for regression. Freeze choices before transfer. Final test data are
off limits until all confirmatory choices including secondary panels are locked.

## Equal information

Work in [-1,1] per coordinate, linearly mapped to the log10 ranges above.
Pay for ten identical initial points in order, then batches of ten.
The unit is a task and start seed. Use independent method streams afterwards.
Run serially with one numerical thread. The schedule balances method positions.
Pilot seeds and subsequent starts are disjoint. Log proposals, evaluated points,
fold attempts, failures, elapsed time and feedback. No caching, pruning or polish.

| Method | Feedback and restrictions |
|---|---|
| ACO, GWO | Native solve, population 10, epoch and max_evals set to budget. Switch RNG once after initialization in this experiment only. |
| Random | Same initialization and independent uniform draws with replacement. No adaptive draws. |
| Local | Poll both signs of each coordinate around the best point. Start at 1/4 width. Halve step per complete sweep within a batch. Clip and halve next base step on no strict improvement. |
| TPE | Enqueue ten points. Multivariate, constant liar, ten startup trials. All suggestions precede any tell in a batch. Pending coordinates are visible, their scores are not. FAIL does not count towards startup. |
| SciPy DE | best1bin, explicit population, deferred updates, zero tolerances, no polish. Full generations only. Report early convergence separately at actual cost. |

Charge repeats and failed calls. Stop a failed evaluation on the first failed
fit or invalid prediction. Return infinity to numeric solvers and FAIL to Optuna.
No valid initialization means no choice. A protocol error or time cap stops
collection. Retain the partial journal. No replacement seeds or automatic retries.
A documented infrastructure rerun must preserve the plan, link both attempts
and count both costs. Missing required runs block a confirmatory conclusion.

## Pilot decision fixed before measurement

Use six starts per task, 60 calls per method and a 1,200 second elapsed cap per
task including setup, controls, search and pilot refits. Check before calls and
fits, record any overrun. Measure controls on full development CV separately for
timing calibration. Never use final test scores for planning.

For each task and candidate simulate 10,000 independent samples at each size
48, 72, 96, 120. Use normal differences centered at 0, 0.5, 1 and 2 times the
threshold, with SD equal to the sample SD of pilot transfer differences floored
at half a threshold. Round digits differences to multiples of 1/360. Stress
extra exact ties at rates 0, 25% and 50%. Separately calculate exact sign-test
power for a 75% conditional win probability at the observed pilot tie fraction.
These are sensitivity scenarios, not estimates of actual win probability.

Select the smallest common size with at least 80% exact power for each pair at
the first Holm cutoff and, at twice the threshold with no extra ties, at least
80% simulated power and 80% probability of interval half-width at most one
threshold. Stop if none fits, no useful variation exists, startup absorbs the
adaptive budget, no post-start improvement occurs on a task, or any required
pilot pair is missing. Report headroom over controls even on a stop. Do not
drop methods or choose a new threshold by pilot ranking.

For each task budget six methods times (60 × N + 12 × 260) calls plus controls,
three fits per call, one refit per choice and per control. Inflate pilot mean
seconds per call by the larger of 1, the full/pilot control CV time ratio and
the squared training-size ratio. Apply the same factor to mean refit time.
Add 25% reserve for setup, checks, reporting and timing variation. Stop if the
projection exceeds four hours for digits or one hour for diabetes on a single
worker. These are elapsed study ceilings including retries, not permission to run.

## Confirmatory analysis reserved for a later decision

| Task | Candidate vs TPE | Planned / valid | W/T/L | Missing | Median and interval | Raw / Holm p | Gain vs controls | Fits / seconds |
|---|---|---|---|---|---|---|---|---|
| digits | ACO | | | | | | | |
| digits | GWO | | | | | | | |
| diabetes | ACO | | | | | | | |
| diabetes | GWO | | | | | | | |

Use two-sided exact sign tests excluding exact ties, p=1 for no differences.
Adjust all four by Holm at 0.05. Keep ties in the median and its equal-tail
order-statistic interval with at least 98.75% marginal coverage. If too few
pairs, leave bounds open. Compare finite pairs for quality. Check sensitivity
giving a valid choice a win over no choice and tying two missing choices.
Require consistent results, adjusted significance, a lower bound above the
useful threshold, gains over both controls and robustness for a recommendation.
Report losses symmetrically and distinguish uncertainty from equivalence.

On the first 12 fresh starts run separate 20 and 120 budgets, translation by
+2 at 60 (undo before decoding), and a live deadline capped at 60 calls.
Set that deadline to the task's median pilot search duration scaled by the
timing factor above. Finish an in-flight batch and charge overshoot. Separately
replay only batches available by the deadline from full logs. Compare order,
overhead, boundary hits and diversity. These and comparisons to DE, Local and
Random are exploratory. No sequential TPE panel.
