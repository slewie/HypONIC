# How soon does a routing ensemble reach a useful score?

This benchmark uses the [RouterBench split and ridge models](../../routerbench/README.md)
and the [FP64 IWPSO loop](../population.py). All inputs are historical.
No inference endpoint or paid API is used. It measures time to a validation
target for an ensemble of routers. The objective and utility units differ
from the original billing experiment.

## Findings

**Keep GPU search experimental.** On the pooled queue compiled CUDA
finished 11 of 12 warm blocks faster than NumPy. Its median full search
was 17.73 ms versus 27.77 ms. Yet it delivered only 4 of 12 targets on
time versus 8 for NumPy. Charging misses raised its mean time to target
to 36.57 ms versus 27.04 ms. Eager CUDA delivered 9 of 12, but its
adjusted saving of 24.4% in one session became a 1.3% slowdown in the
other. On ARC, NumPy finished every full search faster. See the
[block results](data/results.md) and [decision checks](data/decision.md).

Inductor backend calls took 6.23–7.73 s inside first runs lasting 9.3–11.7 s.
Projected full-run crossover on the pooled queue varied from 662 to
1,305 searches. A cache reused for 1,000 searches cannot count on
breaking even. Either GPU path would add device ownership, tensor
validation, synchronization, memory accounting and optional runtime
testing to the package. The compiled path also needs shape and compiler
cache management. The measured benefit does not justify that work.

**Defer a custom Triton optimizer update.** Even on the faster PyTorch
path the [profile](data/profile.md) puts motion and record updates
individually below 2% of plain time on both panels. The pooled objective
itself dominates device activity. Its ARC share falls to 12.2%. There is
no confirmed common 30% operation. Reconsider fusion only with that
evidence and a full-cycle comparison covering tails, ties, device
architectures and compiler versions.

The validation thresholds are pilot-derived proxies. Uniform weights
beat every method's mean final test loss on ARC. On the pooled queue
the three warm means improve on uniform by only 0.29–0.37%. The panels
overlap, the hardware is a single machine, and each series is small.
Different random paths can change the ranking. The measurements do
not establish a difference in search quality or a general advantage
for a processor. No public backend or package dependency was added.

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

The [results](data/results.md) include all 84 searches. Each invocation
starts a new interpreter with empty Inductor and Triton caches. One tiny
matrix multiply initializes BLAS and CUDA. The three first uses share that
runtime, so each can benefit from libraries loaded by an earlier method.
They measure application startup after runtime setup. Each measured search
includes preparing the loss arrays, generating its own random numbers,
returning each checkpoint to the host and a final synchronization.
A separate CPU check recomputes every delivered loss outside the clock.
The [measurements](data/measurements.json) preserve the schedule, seeds,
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
models against the original predictions
before accessing test labels. The [holdout](data/holdout.json) records
counts of correct answers and escalations by seed, bound to the frozen
measurements by SHA-256. No prompts, question labels or model predictions
are in the archive. To replay only the archived tables and figure with
NumPy, run `python -m benchmarks.gpu.quality.report --out build/replay`.
