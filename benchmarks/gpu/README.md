# GPU experiments

The [RouterBench ensemble study](quality/README.md) compares time to a
validation target across NumPy, eager CUDA and compiled CUDA. Its
[repeat results](quality/data/repeat/results.md) separate first use,
warm performance, missed deadlines and matched GPU paths. The two original experiments follow below.

These experiments live in the source tree. Installing HypONIC needs only
NumPy and numexpr. Use a separate environment with the pinned
[requirements](requirements.txt) for CUDA. The reference machine has a Ryzen
7 7735HS and an RTX 4060 Laptop (8 GiB, SM 8.9, 101376 bytes opt-in shared
memory), driver 617.14, CUDA runtime 13.2, PyTorch 2.15.0+cu132, Triton 3.9.0,
bundled ptxas 12.9.86, GCC 9.4 and CPython 3.12.11 on Linux x86-64.
The [protocol constants](protocol.py) are shared with offline tests.

## Reproduce the measurements

Run from the root of a source checkout with one visible NVIDIA GPU.
Use a fresh output directory to keep the archived logs intact. Keep other
GPU jobs idle. The CPU runner and graph capture both need a host compiler.

```bash
uv venv --python 3.12.11 /tmp/hyponic-gpu
source /tmp/hyponic-gpu/bin/activate
uv pip install -r benchmarks/gpu/requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export TRITON_DEFAULT_FP_FUSION=1 TORCHINDUCTOR_COMPILE_THREADS=2
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
python -m pytest -q tests/test_gpu_*.py
python -m benchmarks.gpu.demo
out=build/gpu
python -m benchmarks.gpu.environment "$out"
python -m benchmarks.gpu.tune "$out"
python -m benchmarks.gpu.profile "$out"
# Optional, requires CUDA activity tracing
python -m benchmarks.gpu.activity "$out" --collect
python -m benchmarks.gpu.transfer "$out" --collect

# Separate timing session with frozen choices
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
python -m benchmarks.gpu.environment "$out" --repeat
python -m benchmarks.gpu.profile "$out/repeat"
python -m benchmarks.gpu.repeat "$out" --collect
```

[Environment manifest](data/environment.json) · [Archived logs](data) ·
[Technical note](results.md). The demonstration runs eight cold trials on
one shape and checks the winner on fresh operands. CUDA tests skip when
the runtime or the device is unavailable.

Rebuild the offline outputs using the normal test dependencies.
Use `out=build/gpu` to analyze your own logs.

```bash
out=benchmarks/gpu/data
python -m benchmarks.gpu.analysis "$out"
python -m benchmarks.gpu.policies "$out"
python -m benchmarks.gpu.profile_report "$out"
python -m benchmarks.gpu.transfer "$out"
python -m benchmarks.gpu.figures "$out"
python -m benchmarks.gpu.activity benchmarks/gpu/diagnostics
python -m benchmarks.gpu.profile_report "$out/repeat"
python -m benchmarks.gpu.repeat "$out"
python -m benchmarks.gpu.sensitivity "$out"
```

### Log identity

The archived JSON from commit 199d006 predates graph replay validation
and session identifiers. [Content digests](archive.json) pin those files
to their original paths. They cannot establish missing device telemetry
or the time at which decisions were frozen.

Fresh runs write a new environment manifest for each session. The repeated
session references the first. Each log binds its role, shape, grid, input
seeds, protocol version and measurements to the manifest. Selection files
pin source scores and per-method, mode and seed choices before transfer.
Use a new directory for each experiment. Existing measurements stay intact.
Checksums guard against accidental file mixing and edits.

## A. How much does tuning a matrix product cost?

Use dense A[M,K] @ B[K,N], contiguous or transposed positive-stride inputs,
FP16 input and output, FP32 accumulation, reduced precision reductions off
in torch.mm. The reference and baseline (including graph capture) use the
standard split-K allowance and restore both settings on exit. Run serially
because cuBLAS settings are process-wide. Use uniform [-1,1] inputs,
a fixed seed for tuning and new draws for verification. Also test zero,
signed extremes, NaN and infinity rejection and incomplete tiles. Reject nonfinite or missing output and any element
outside atol=0.02, rtol=0.01 against torch.mm with identical operands.
Check the eager output and replay the captured graph into a poisoned
buffer before and after timing. Validation is outside CUDA event pairs
and inside the search clock. Failed calls consume slots. If all first four
calls fail, every budgeted method stops with invalid_start and four paid
misses. Exhaustive search completes the grid and reports empty_grid if
no tile qualifies. Missing winners count as misses and make payback
unavailable. The offline control skips incomplete timing grids.

| Grid | Source M,N,K | Transfer M,N,K | Proposals | Exhaustive |
|---|---|---|---:|---:|
| Small | 256,256,256 | 257,193,259 | 8 | 16 |
| Large | 1023,1001,513 | 1024,1024,512 | 16 | up to 72 |

Exclude tiles whose staged FP16 input footprint exceeds 96 KiB. This is
a conservative policy. Record actual build failures separately. Limit live
tensor allocations to 2 GiB and abort on an unsupported device. Compare
HypONIC Random and IWPSO (four particles, unique proposals), independent
Optuna TPE (four startup trials, charge and repair repeats uniformly) and
native triton.autotune on the full eligible grid. Give TPE the same legal
domain and record repairs. Use seeds 0–4 and rotate method order. Keep
cold compilation caches private. Precompile every legal tile for warm
runs and discard all prior scores. Exclude imports, context creation,
input and reference preparation from all tuning clocks.

The native tuner receives all admissible configs in shuffled order and a
custom `do_bench` callback sharing the validity gate and timer with the
budgeted methods. A fresh JIT function and temporary disk cache isolate
each cold search. The warm series shares one fully populated cache per
shape. No scores or optimizer state carry over. The compilation listener
counts completed builds and disk hits. First-launch time includes loading
and dispatch. The source logs also contain the preheating measurements in
eligible grid order. The `origin` field identifies repairs. For TPE a
replaced suggestion is marked failed in Optuna and the measured replacement
is added as a completed trial. Each proposal spends one evaluation slot.

Use 5 warmups and the median of 7 synchronized CUDA event samples, each
with 32 calls in a CUDA graph, to reduce Python launch gaps. Record host
time separately. Include compilation, validation, graph setup, failed calls
and optimizer overhead in elapsed tuning time. Independently remeasure the
grid in shuffled order after selection. Define success as at most 5% slower
than the fastest verified tile (exact measured small grid if complete,
best observed large grid). Report both first encounter and returned winner.
Treat seeds as descriptive repeats on one device. Use torch.mm as a separate
speed reference. Freeze winners before transfer, then retune exhaustively.
Break-even calls = ceil(extra setup time / positive time saved per call).
No saving means no finite break-even.

For new measurements the monitor samples GPU temperature, clock and
utilization before each search, transfer evaluation and verification block.
Unsupported readings carry an explicit reason. Ordered positions and a
torch.mm reference after each group of four evaluations and the remaining
tail expose drift. Those reference calls inside search count toward elapsed
setup time. They never enter optimizer feedback. Fresh logs therefore have
different overhead from the archived timing series. Score verification
after selection is diagnostic and never changes the winner.

## B. When does running the swarm on the device help?

Compare vectorized NumPy (one BLAS thread) with eager CUDA and, where
available, torch.compile. Minimize over [-1,1] in FP64 with the shipped
IWPSO defaults (w=0.8, a1=a2=0.5). State consists of contiguous [P,D]
coordinates, velocities, personal positions, [P] personal scores and
one global record. Draw positions, then velocities in [-2,2], then two
shared uniform scalars per generation. Clip positions only. Count every
evaluated row, update strict improvements in row order and retain the first
winner on ties. Charge nonfinite rows as +infinity, reject an entirely
invalid initial batch. A partial batch updates only its prefix. Compare all
state against the scalar implementation using the same random draws at
atol=rtol=1e-10. Time native seeded generators, so equal seeds across
backends do not imply paired trajectories.

* Sphere, mean squared coordinate <= 0.10. P × D = 32 × 16, 256 × 64,
  1024 × 128 and 4096 × 256.
* Ensemble, 256 × 64. Minimize mean squared error <= 0.05 on fixed,
  synthetic predictions for 512 examples. Normalize nonnegative weights
  (x+1) by row sum, using uniform weights for a zero sum. This measures
  optimizer cost on an applied objective, with no generalization claim.

Run the initial population and 20 updates. Report synchronized wall time
through host result delivery and first target hit separately. Retain misses.
Include input transfers and RNG. Separate first use, steady state (seeds 0–4)
and instrumented profiles. Compare peak working memory and distinguish
allocator accounting. A custom optimizer kernel requires a stage taking at
least 30% of full time and a demonstrated 20% full-cycle improvement on
two sizes before adoption. Keep the prototype outside the package.

For the ensemble use NumPy seed 42. Each predictor adds a fixed bias
(64 evenly spaced values from −1.12 to 1.88) and independent Gaussian
noise (standard deviation 1.3) to a common standard normal target.
Generate the dataset outside the clock. Transfer it at each GPU search.
Compile motion, objective and record updates separately with dynamic
shapes. The first call uses seed 777. The same process can reuse graphs
across sizes. Rotate backend order during steady-state measurement.
Use one replay for synchronized target checks and one for per-stage
events. Trace CPU memory in an additional pass. The independent second
session repeats the search profile and the verification grids for all
four matrix shapes. It reuses seeds and frozen tuning choices.

CPU CI checks scheduling, numerical semantics and report calculations.
CUDA accuracy, event timings, compilation and memory require a real GPU.
Allow 30 minutes per full run and keep incomplete runs out of aggregates.
