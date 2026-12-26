# Should the last two evaluations confirm the leaders?

This experiment prices a tuning decision for 1,000 sequential requests on one warm
CPU. Each request retrieves the exact highest inner product document per query.
The data are generated locally. No model or service is required.

**[Results](results.md) · [Paired paths](pairs.csv) · [Control log](evaluation/README.md)**

Keep ordinary selection for this workload. At 20 calls local reached the
held-out target in 57/84 paths with either choice. All 57 paths that tried
a good ID selected one already. Changing how candidates are proposed could
affect the other 27 paths. Repeating the same finalists cannot reach an
unseen ID. The 17.66% cutoff fired on every path across all methods.
The experiment mainly compares fixed repeats with two additional proposals.

At full budget ordinary TPE reached the target on 84/84 paths and had a
lower mean total bill than ordinary local for 1,000 requests. Its average
search cost was 79.79 ms versus 42.03 ms. At 55 ms the target counts were
56/84 for TPE and 57/84 for local. Each method's misses at that deadline
came from a single shared starting pair (seed 17, IDs 14 and 34). The same
three starts are reused across blocks. A one-path margin gives little
evidence about other starts. The full grid also fits this small problem
and costs less to search than ordinary TPE here.

A direct test of the adaptive switch needs independent calibration under
the same warm-up schedule, evidence on development data that both branches
occur, and a fresh locked evaluation. At this scale another two development
and 28 evaluation blocks have a combined cap of five CPU wall-clock minutes
plus calibration. No claim extends to other processors, llama.cpp or GPU kernels.

## Registered design

[Protocol v1](protocol.json) fixes the choices below before the evaluation.
The workload is 96 queries against 6,144 documents in 64 dimensions. Entries
are small integers in float32 so accumulation is exact. The first matching
document wins ties. Each tile must give the same IDs as the dense reference.
The 36 IDs follow the row-major product in [workload.py](workload.py).
The operational limit is 512 KiB for the largest temporary score matrix only.
This is a soft constraint, measured on execution. It excludes inputs, output,
BLAS workspace and the harness. All tiles are safe to run on the test host.

* ID 14 (32 by 1,024) is the existing feasible service. Inputs, reference,
  BLAS initialization, warm-up and process setup are shared infrastructure.
  Switching the two loop bounds requires no conversion or deployment.
* Random sampling without replacement, local search and Optuna TPE start
  with the baseline and the same seeded second ID. Each asks for two unique
  IDs before either answer is returned. Responses follow ask order. Reject
  duplicates before dispatch and replace with unseen points. Expose identical
  latency and constraint feedback. No extra ten-trial comparison.
  If both initial Random calls fail, restart Random with only the remaining
  budget. Exclude every issued ID and advance the seed by the number issued.
  Keep all failed calls and their costs. Validate the paths before freezing
  the search record.
* Each method and seed has one prefix of 18 attempts. Ordinary buys two new
  IDs. Fixed remeasures the best two feasible IDs once each. Adaptive does so
  when their gap divided by the faster time is at most 0.176634. Otherwise
  buy new IDs. With fewer than two feasible leaders or no usable calibration,
  buy new IDs. Stop on exhaustion. Rank by arithmetic mean then smaller ID.
  A failure, an incorrect answer, a measured timeout (over 50 ms including
  verification) or any cap violation excludes that ID, even on a repeat.
  All dispatched attempts count. Retain the baseline if no winner survives.
* Each block uses one randomized first sweep and one independently ordered
  fresh repeat sweep on the same input. A path sees only the cells it buys.
  Paired policies share a physical observation for the same ID and occurrence.
  Alternate method order across runs and bracket sweeps with baseline probes.
  Use a single BLAS thread. Record real serial evaluator work including checks,
  plus coordinator time for construction, proposals, feedback, selection and
  flushed local checkpoints. Reconstruct standalone cost C by adding these
  disjoint times. Report a secondary retrospective 55 ms affordable prefix,
  including only fully completed pairs. This is a replay estimate, excluding
  in-flight work, process startup and all unpurchased cells.
* Lock the complete search record before launching any validation process.
  Use separate processes and fresh inputs per block and phase, seeds start
  + 2 × block + phase (zero-based). The held-out panel uses the median of
  five randomized sweeps per ID. Controls never revise the selected ID.
  A failed or infeasible validation invalidates the ID. Score such a policy
  as fallback with sunk C. If baseline validation fails, flag the entire
  comparison as incomplete. Ignore no failed searches.
* Compare retaining N × t0 against C + N × t1 including all losses. The
  primary paired benefit is (ordinary total − adaptive total) / (N × t0)
  for local at 20 attempts. Average the three seed pairs within each block
  before averaging blocks. Positive favors adaptive. Resample whole blocks
  with replacement for a two-sided percentile 95% interval. A lower endpoint
  above 5% and leave-one-block-out means above 5% warrant a transfer study.
  An upper endpoint below zero favors ordinary. Otherwise keep ordinary
  pending more evidence. No automatic changes to the package.
* Other contrasts are exploratory. Good means within 5% of the fastest
  feasible held-out ID. Report whether a good ID was tried, made the final
  two or won. Use the first completed batch containing one for time to target.
  Compare against retention, ordinary random search and exhaustive first sweep.
  The validation optimum is a diagnostic bound. It cannot guide selection.

## Calibration and limits

[Calibration](pilot.json) contains three shuffled feasible sweeps on each
of 12 inputs (100–111). Regenerate separately with
`python -m benchmarks.noisy.calibrate`. The 75th percentile of first/second
relative discrepancies was 17.6634%. A planning proxy compares the first
winner with the best of the same top two after a second sweep, priced on
the third sweep. Its paired SD was 8.98% of baseline. The normal approximation
(2.8 × 0.089793 / 0.05)² suggests 26 blocks. Use 28, with no interim stopping
for performance. This proxy omits proposal costs and new draws. It cannot
guarantee power. Development has two separate blocks and a 60 s cap. The
evaluation cap is 240 s including worker startup. Stop on timeout. Report
shortfalls descriptively. One host and consecutive processes limit transfer
and can share drift even with independent generated inputs.

Earlier traces illustrate two failure modes. Fifty local starts sharing one
mistimed observation can all miss a good finalist together. In a separate
warm grid six of fifteen searches saw a good tile and all six chose it.
Repeats have no selection headroom on those six paths. Neither archive supplies
fresh repeats. Faster service can also lose money. Saving 4.644 ms on each
of 100 requests recovers only 0.4644 s of a 62.797 s search.


## Reproduce the comparison

Use the repository root and the [benchmark dependencies](../requirements.txt)
for full replay. The development and evaluation directories contain recorded
data. Choose an unused output path for a new run.

```sh
python -m benchmarks.noisy.run --series development --output scratch-dev
python -m benchmarks.noisy.analysis development scratch-dev --audit --csv dev.csv
python -m benchmarks.noisy.analysis development benchmarks/noisy/development --audit
```

Rebuild the checked-in evaluation with the first two commands below.
The last two commands collect and summarize new measurements in separate directories.

```sh
python -m benchmarks.noisy.analysis evaluation benchmarks/noisy/evaluation --audit --csv paths.csv
python -m benchmarks.noisy.report benchmarks/noisy/evaluation benchmarks/noisy
python -m benchmarks.noisy.run --series evaluation --output scratch-eval
python -m benchmarks.noisy.analysis evaluation scratch-eval --csv fresh.csv
```

[Development table](development/table.md) uses two blocks. Each JSONL line
contains one input, worker identity, environment and ordered ledger. The
first and last control probes and probes between sweeps are excluded from
decisions. Physical attempt numbers index the ledger from zero. The session,
phase and block scope those numbers. The search file also stores each path's
method, seed, prefix, last batches and rule-specific branch and decision cost.
The first ID in a batch's `top` is the current winner. Read `tpe` as pairs
of raw ID and actual Optuna trial number. A replaced duplicate gets FAIL on
the preceding trial. Resolve `attempts` through the ledger for the evaluated
IDs. Failures get no objective. Successful over-cap measurements feed back
the excess in bytes. Use the same feasible-first score transformation for TPE
and the library. Every decision is based on the recorded first or second
physical measurement. A replay performs no new workload calls.

Each new `frozen.json` includes the protocol, grid order, baseline ID, tile
cap and timeout. Both analysis and report check these parameters against
the running configuration before writing anything. For archives predating
this snapshot the original collector digest identifies the v1 settings.
An unknown collector without a snapshot is rejected. Restore the matching
protocol to read an existing run. Use a new directory when collecting with
different settings.

The CSV includes complete ID sequences, service times, errors, repeat costs,
fallback, time to target (blank for misses) and break-even request counts.
Durations are integer ns. Checkpoints append JSON records to a temporary file
and flush to the OS. There is no durable storage or remote executor in the
priced path. The file hashes detect accidental changes, without attesting
to the origin of the data. The optional audit regenerates every proposal
and input digest. It requires the recorded source and compatible packages.
The archived runs from `4002b83` also allow the reviewed replay revision
that handles failed Random starts. Neither archive contains a failed start.
