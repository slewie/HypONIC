# How soon does a routing ensemble reach a useful score?

This benchmark uses the [RouterBench split and ridge models](../../routerbench/README.md)
and the [FP64 IWPSO loop](../population.py). All inputs are historical.
No inference endpoint or paid API is used. It measures time to a validation
target for an ensemble of routers. The objective and utility units differ
from the original billing experiment.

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
