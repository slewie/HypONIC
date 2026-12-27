# How soon does a routing ensemble reach a useful score?

This benchmark uses the [RouterBench split and ridge models](../../routerbench/README.md)
and the [FP64 IWPSO loop](../population.py). All inputs are historical.
No inference endpoint or paid API is used. It measures time to a validation
target for an ensemble of routers. The objective and utility units differ
from the original billing experiment.

## Findings after the repeat

**Keep GPU search experimental.** On the pooled queue, compiled CUDA
finished all 12 warm blocks faster than NumPy. On ARC, NumPy finished
all 12 faster. With startup amortized over 1,000 searches, compiled CUDA
passed the delivery criteria in one of four panel-session comparisons.
Eager passed one other comparison. The same method must pass all four.
See the [repeat results](data/repeat/results.md), [decision checks](data/repeat/decision.md)
and [profile](data/repeat/profile.md).

| Warm searches | NumPy full median | Compiled full median | Timely NumPy | Timely eager | Timely compiled |
|---|---:|---:|---:|---:|---:|
| ARC | 4.78 ms | 15.95 ms | 2/12 | 8/12 | 7/12 |
| Pooled | 33.35 ms | 24.66 ms | 2/12 | 5/12 | 7/12 |

No warm hit arrived late in either series. The hit counts therefore
reflect which paths reached the target within the evaluation budget.
In the [original series](data/results.md), NumPy reached the pooled
target in 8/12 warm runs and compiled in 4/12. The ranking reversed
with fresh seeds. Keep the two series separate. Neither comparison
establishes a difference in search quality.

The repeat added [48 matched GPU pairs](data/repeat/results.md#matched-gpu-replays).
Both methods reproduced every checkpoint loss. Compiled finished the
full search faster in all 48 pairs. Both delivered 15/24 ARC targets
and 12/24 pooled targets by the deadline. The comparison isolates
execution on the same GPU paths after warm-up. CPU and CUDA draw
different paths in the primary experiment.

### When is compilation worth paying for?

On the pooled queue the two sessions project parity with NumPy after
759 and 1,665 full searches using warm medians. Using means gives
829 and 1,678. At 1,000 searches the median scenario saves 2.95 s
in one session and costs an extra 5.04 s in the other. On ARC there is
no steady saving. One machine, two first uses per panel and six warm
runs per session leave substantial uncertainty. The numbers are
conditional on reusing the compiled graphs. They exclude training,
top-level imports and creation of the CUDA context.

The original Python integer loss offset specialized the full and tail
graphs on its value. This limited reuse when labels changed. In the
repeat, a device FP64 scalar carries the offset. Both sizes handled
eight different offsets with no further compilation. The timed search
includes this transfer. These checks cover one layout, dtype and budget.
The original [profile](data/profile.md) and [decision](data/decision.md)
remain available with the original measurements.

### Scope of support

The repeat's mean final loss on the ARC test set still favors uniform
weights over every search method. On pooled test questions warm search
means improve on uniform by only 0.35–0.50%. The two panels overlap.
Given the inconsistent time savings, this study does not justify
maintaining device ownership, tensor validation, memory accounting,
synchronization, cache management and optional runtime testing in the
public package. The experiment adds no package dependency.

**Defer the custom Triton optimizer update.** On compiled CUDA each
motion or record-update scope stays below 3% of plain time by the
activity screen. The application objective reaches 81.8% on pooled
data but only 15.1% on ARC. The profile does not identify a common
removable 30% operation. Launch gaps cannot be attributed to a kernel.

## Workload and pilot

Fit 16 TF-IDF ridge models on the 15,752 training questions to predict
the accuracy gain from escalating a prompt. Save their estimates once.
For each candidate, add one to each coordinate in [−1, 1], normalize the
nonnegative weights (uniform at zero) and route to the stronger model
when the weighted gain reaches 0.15. An error costs 20 units and an
escalation costs three. This illustrative trade-off requires three extra
correct answers per 20 escalations. It gives a discontinuous search
objective. Each update scores the entire population with one matrix
product, a threshold and a reduction. Compare with uniform weights and
the single model with the lowest validation loss, ties by model index.

ARC-Challenge alone represents a specialist queue (306 validation
questions). The pooled queue includes all three families (4,915). They
overlap and are reported separately. Both use the same trained models.
The test groups (314 and 4,887 questions) are only scored after freezing
all searches. The underlying public split was previously used in M5.

Use 256 particles for 20 full batches and one partial batch of 37,
5,157 candidates in total. The [pilot](data/pilot.json) uses seeds 101–108
only. Round down the median best loss at batch 12, slightly past halfway.
The targets are 857 and 28,935. Six and four pilot runs reached them,
respectively. The best single models scored 917 and 29,141. On the first
five pilot seeds, a separate NumPy timing sweep selected the lowest median
of 1, 2, 4 and 8 BLAS threads on each size (4 and 8). NumPy reuses a full
workspace and reduces the threshold mask with a matrix-vector product.

## Predeclared comparison

* Run NumPy, eager CUDA and compiled CUDA in FP64. Before timing, compare
  full optimizer states on a common random tape including a tied case,
  Sphere as a technical control and the partial batch. Require identical
  integer losses and record decisions, with 1e-10 absolute tolerance for
  floating state. An invalid numerical check blocks the comparison.
* Use two fresh sessions per size. Each has one cold triplet and six
  warm blocks, one of each possible order, shuffled. Seeds are distinct
  across all searches. Each backend gets two first uses and 12 warm runs
  per size. Report both sessions. No outcome-based retries.
* Time from in-memory preparation through host delivery, including transfers,
  random draws and synchronization. Exclude training, disk reads, imports
  and runtime initialization. Check every 512 evaluations and at the end.
  A result must reach the host by 50 ms. This interactive refresh budget
  sits above both pilot CPU medians. Keep running for equal-budget quality.
  Charge the full 50 ms for misses, including late arrivals. Report actual
  elapsed time independently of this cap.
* Limit search tensor or traced array allocations to 2 GiB. Keep diagnostic
  traces separate. Limit each cold/warm session to 240 seconds, parity
  and profiling to 360 seconds total, on one local GPU. No parallel swarms.
* For a service reusing each compiled shape for 1,000 searches, add
  positive first-use excess over the median warm full run divided by
  1,000 to mean capped time. This models a separately paid warm-up.
  Report a crossover against the faster alternative using full runs.
* Consider a GPU interface only if the **same** backend reduces this
  adjusted time by at least 20% versus NumPy with at least as many timely
  successes in each session and size, no failed runs, and mean final test
  loss per question (divided by 20) within 0.005 of NumPy or better.
  Treat these as practical gates, without statistical significance claims.
* A custom kernel needs separate evidence that the same removable operation
  accounts for at least 30% of full search time on both sizes. Its own
  acceptance criterion is at least 20% end-to-end over the faster PyTorch
  implementation on both sizes. Event intervals alone cannot qualify.


## Repeat protocol after review

The primary repeat uses fresh seeds (offset 20,000) with the same targets,
budget, thread counts, checkpoint cadence, order-balancing rule, two
sessions per panel and decision criteria. Keep the original runs separate.
The public test split has already been used. Repeated scoring checks
generalization on that split and cannot provide fresh independent evidence.

After the primary triplets, replay all 12 warm CUDA seeds of that session
on **both** GPU implementations, alternating which runs first. Require
matching loss at every checkpoint, including the partial batch. Report
this matched comparison separately. It reuses paths, so it adds no
independent trials. The cross-device check uses explicit random draws
outside the timer because NumPy and PyTorch have different generators.

Separate misses by evaluation budget from late hits. Remove each complete
warm block in turn, retaining the cold triplet, to show sensitivity of the
adjusted saving. These ranges are descriptive. Neither a confidence interval
nor a new acceptance criterion is implied. Keep both startup projections
(medians for the original decision and means for cumulative cost).
Use a new process per session. A change of labels at fixed shape must
pass the numerical checks without further compiler calls after warm-up.

## Numerical and instrumentation checks

The [profile](data/profile.md) separates wall time, CUDA intervals and
actual device activity. Each of three seeds gets three rotating passes
per backend. Only the checkpoint pass matches the timed search. A fourth,
profiled GPU replay records activity by launch scope. Exclude GPU user
annotations, which would count nested kernels twice. Check the total
against launches attributed through CPU scopes. The CPU memory replay
uses tracemalloc. Device memory uses peak allocated bytes from PyTorch.
Neither measures the footprint of the compiler or the entire process.

Prepare [the public split](../../routerbench/README.md) under
`build/routerbench`. Use the RouterBench environment with one BLAS
thread for fitting. The archived fit used Python 3.13.13, NumPy 2.5.5,
SciPy 1.18.1 and scikit-learn 1.10.0. Keep the generated arrays local. The frozen hashes
include FP64 predictions, so a change in the fitting environment may
require a new pilot. The next steps use the [GPU environment](../README.md)
and its thread settings, from the repository root.

```bash
python -m benchmarks.gpu.quality.workload prepare
python -m benchmarks.gpu.quality.workload pilot
# In the GPU environment
python -m benchmarks.gpu.quality.cpu_pilot
mkdir build/gpu-quality/repeat
timeout 360 python -m benchmarks.gpu.quality.diagnostics build/gpu-quality/repeat/profile.json
```

Rebuild the archived table on CPU with
`python -m benchmarks.gpu.quality.evidence`. Any failure in the numerical,
memory or activity checks blocks timing. Keep failed attempts and their
errors separate from completed comparisons.


## Timing and scoring

Each series includes 84 primary searches. The repeat adds 96 matched
replays after the primary measurements. Each invocation
starts a new interpreter with empty Inductor and Triton caches. One tiny
matrix multiply initializes BLAS and CUDA. The three first uses share that
runtime, so each can benefit from libraries loaded by an earlier method.
They measure application startup after runtime setup. Each measured search
includes preparing the loss arrays, generating its own random numbers,
returning each checkpoint to the host and a final synchronization.
A separate CPU check recomputes every delivered loss outside the clock.
The [repeat measurements](data/repeat/measurements.json) preserve the schedule, seeds,
checkpoint triples (evaluation count, validation loss, elapsed ms), first
crossing and final coordinates, compilation durations and peak bytes.
A failed or incomplete session blocks the report.

```bash
# With the GPU environment and the same inputs as the diagnostics
timeout 240 python -m benchmarks.gpu.quality.collect arc 0
timeout 240 python -m benchmarks.gpu.quality.collect pool 0
timeout 240 python -m benchmarks.gpu.quality.collect pool 1
timeout 240 python -m benchmarks.gpu.quality.collect arc 1
# Back in the original fitting environment with one BLAS thread
selection=$(python -m benchmarks.gpu.quality.results freeze)
echo "$selection"
python -m benchmarks.gpu.quality.results score --expected "$selection"
python -m benchmarks.gpu.quality.report --source build/gpu-quality/repeat --out build/gpu-quality/tables
```

Freeze validates the schedule and selected coordinates against validation
data. Keep the printed digest separately. It binds the measurements,
protocol, pilot and single-model choices. Scoring verifies that digest,
checks the selected points and baselines again, then checks the refitted
models against the original predictions before accessing test labels.
The [repeat holdout](data/repeat/holdout.json) records
counts of correct answers and escalations by seed, bound to the frozen
measurements by SHA-256. No prompts, question labels or model predictions
are in the archive. To replay only the archived tables and figure with
NumPy, choose the original series or the repeat explicitly.

```bash
python -m benchmarks.gpu.quality.report --source benchmarks/gpu/quality/data --out build/replay
python -m benchmarks.gpu.quality.report --source benchmarks/gpu/quality/data/repeat --out build/replay-repeat
```

The [frozen repeat](data/repeat/freeze.json) has canonical digest
`5326cc088b7a81d4b9674c3931306b210ef4b045ed6397139e33d3d1791e206b`.
The four raw JSON files in that directory can also be replayed from
a copy using this checkout. Supply exactly one diagnostics file
(`diagnostics.json` in archives, `profile.json` in a fresh run).
