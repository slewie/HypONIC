# What the GPU changed

On one RTX 4060 Laptop, the largest speedup came from running a whole
population on the GPU. Tuning a separate matrix product gave a much less
consistent return. These are measurements of two source-only experiments
on one device with five seeds. [Protocol and reproduction](README.md).

## 1. Choosing a tile

[Search times and winners](data/tuning.md) · [Transfer costs](data/transfer.md)
· [Second timing session](data/repeat/timings.md)

![Cold winners meeting the speed target](data/tuning.svg)

The 80 searches used 1,580 candidate evaluations with 790 cold builds.
There were no failed evaluations. Each shape had one preheated cache
and five new operand draws for checking the complete eligible grid.
The unit of replication for selection is a search seed. Winners often
repeat and share verification measurements. The counts describe these
runs and do not establish a general ranking.

The [selection audit](data/policies.md) traces the 14 successful TPE
selections. Four were startup proposals and ten were uniform replacements
for duplicates. The sampler still affects which tiles remain. In the large
warm series, one of two IWPSO successes also came from repair. These counts
compare complete policies. On shared exhaustive timing tables with the
same four initial tiles and batch feedback, large warm IWPSO returned
4/5 qualifying winners, Random 3/5 and TPE 2/5, both with paid duplicates
and with repair. This offline control reuses measurements and contributes
no new hardware runs.

* **256 × 256 × 256.** With eight cold evaluations, IWPSO visited a
  qualifying tile in every run yet returned one in 0/5. TPE selected
  tile 3 in all five runs. At 8.736 µs against 9.664 µs for torch.mm,
  the median TPE setup cost took about 3.26 million calls to recover.
  Exhaustive tuning used 16 calls and took twice as long in the median.
* **1023 × 1001 × 513.** Even the fastest verified tile (54.784 µs)
  trailed torch.mm (52.245 µs). With compilation already paid for,
  Random, IWPSO and TPE selected a qualifying tile in 1/5, 2/5 and
  3/5 searches using 16 calls each. Native autotune reached 5/5 with
  70 calls. Cold autotune also visited every tile but returned a
  qualifying one in 0/5. A single ranking by noisy times can discard a
  good proposal even after exhaustive enumeration.
* **Transfer.** All 22 distinct shape and winner combinations passed.
  For 257 × 193 × 259, TPE transferred the same tile that retuning
  selected. For 1024 × 1024 × 512 the median transferred IWPSO tile
  time was 42.304 µs. A fresh exhaustive search returned 40.480 µs
  after about 40 seconds. Retuning saved time in three of the five
  IWPSO cases and needed about 10.87 million calls in the median of
  those three. These break-even estimates depend on a small difference
  of noisy graph timings. They exclude application overhead.

In the second session the large source again favored torch.mm (51.640
vs 54.592 µs). The small source was much faster for both implementations
(4.000 vs 3.616 µs). Three of the same five cold IWPSO winners now met
the 5% target. The two sets of timings measure sensitivity to session
conditions on a laptop with uncontrolled clocks. They do not give ten
independent search seeds. Absolute break-even counts are illustrative.
The [two-session sensitivity tables](data/sensitivity.md) reuse the original
setup costs. For example, cold TPE on the small source goes from 3.26
to 7.87 million calls. Three of five cold IWPSO choices save time in
the repeat, compared with zero in the original session.

## 2. Running IWPSO in batches

[Stage profiles, success rates and memory](data/population.md) ·
[Repeated profile](data/repeat/population.md)

![Full search milliseconds by size and backend](data/population.svg)

The comparison uses vectorized NumPy on one BLAS thread as its CPU
reference. All methods run 21 populations including initialization.
Times below are ratios of steady-state medians at an equal evaluation
budget. A separate synchronized replay measures hitting the target.

| Workload | NumPy ms | Compiled CUDA ms | CPU time / GPU time | Target hits CPU, GPU |
|---|---:|---:|---:|---:|
| Sphere 32 × 16 | 1.62 | 11.06 | 0.15× | 5/5, 5/5 |
| Sphere 256 × 64 | 3.72 | 11.41 | 0.33× | 5/5, 5/5 |
| Sphere 1024 × 128 | 18.79 | 11.16 | 1.68× | 3/5, 4/5 |
| Sphere 4096 × 256 | 425.94 | 11.24 | 37.90× | 5/5, 2/5 |
| Synthetic ensemble 256 × 64 | 17.92 | 14.08 | 1.27× | 5/5, 5/5 |

The largest population took 399.46 vs 10.40 ms in the repeat. Its
quality gap persisted with the same seeds. CPU and CUDA draw different
random trajectories. With identical draws the batch states matched the
shipped optimizer in the parity tests. Eager and compiled CUDA agreed
on all 525 steady-state checkpoints within tolerance. The large throughput
gain does not establish a comparable improvement in time to quality.

On the ensemble the median target time was 3.45 ms on CPU and 4.46 ms
with compiled CUDA. The repeat reversed this ordering (4.52 and 3.70 ms).
Compilation also matters. The first compiled Sphere run cost 19.28 s
in one session and 8.78 s in the other. Later shapes could reuse code.
These timings include native RNG and host delivery of the winner.
They exclude imports, context creation and synthetic data generation.

## Scope of the result

The [small example](demo.py) demonstrates validated external tuning with
the public Study interface. The batch experiment owns mutable device arrays
and a batch objective. A supported backend would need explicit contracts
for device ownership, numerical precision, failure handling and RNG replay.
The installed optimizer continues to use its existing implementation.

Record updates took 31–33% of the instrumented compiled search on the
first three Sphere sizes in both sessions. The [profiling diagnostic](diagnostics/activity.md)
compares those intervals with host submission time and device activity.
The intervals include gaps between launches and the instrumentation
changes elapsed time. The 30% threshold on the full search remains
unconfirmed. An isolated 30% share would have to
become about three times faster to cut full time by 20%, even assuming
zero extra overhead. The largest Sphere case spent 52% on motion in the
first session and 33% in the repeat. The ensemble was dominated by the
objective. There is no measured 20% full-cycle improvement from a custom
optimizer kernel on two sizes. Fusion remains a hypothesis. A decision
requires end-to-end trials with matched inputs and quality against the
fastest PyTorch implementation.
