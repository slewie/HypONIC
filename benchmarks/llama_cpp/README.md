# Local llama.cpp benchmarks

- [Joint latency](joint.md) checks the original throughput selections.
- [Workload grids](grid.md) compare independent short and prompt-heavy searches.
  The long profile's first pick took 136.10 ms on the second pass, compared with
  141.44 ms for default. The short profile showed little difference.
- [Search strategies](comparison.md) compare six methods across 50 seeds on
  two measured tables. [Sensitivity](sensitivity.md) examines shared starts and measurement variation.
  [Budget results](budget.md) cover duplicates and batching.
- [Warm serving](serving.md) tests five settings on the same 24 extraction requests
  with two clients and constraints on response time, memory and exact answers.
- [Tuning payback](payback/README.md) prices search and ten deployments for 32,000
  synthetic orders. The local pick would save 3.60% on average against the
  primary default after search, below the 8.10% threshold for switching.

## Original generation benchmark

**The default held up well on this host.** Across three seeds after 20 calls,
median confirmed TG was 378.70 tokens/s for IWPSO, 375.95 for Random and
374.63 for TPE. The separately remeasured default reached 380.66. The fastest
of eight grid settings reached 381.26 (+0.16%). Small differences fall within
the observed run-to-run variation. For example, setting 95 uses the same
effective short-workload knobs as default and measured 2.18% lower on fresh runs.

![Observed throughput over time and independently remeasured generation rates](time.svg)

The left panel shows the median best feasible observation across three seeds,
starting once each has found a feasible setting. Time stops at the common horizon.
Each row on the right shows seeds 11, 29 and 47 from top to bottom. Dots use three
fresh measurements per selection. Ranges show observed extrema.

The original search targets TG under a PP floor. [Joint measurements](joint.md)
time the prompt and decode together with the prompt still in context. These
are separate objectives. Use the direct PG column for compute time and payback.
The earlier sum of two independent timings is retained as a diagnostic.

On the longer workload seven of the nine final selections missed the PP floor.
The other two improved TG by 2.60% and 1.95%, yet their lower prompt rates added
an estimated 12.39 and 16.51 ms per equivalent request. In this approximation all nine searches lacked
positive savings on either workload. These results apply to
the model, device and profiles below.

[Search results](results.md) · [Transfer and break-even](transfer.md) · [Reproduction](#reproduce-the-experiment)

## Quick check without a GPU

Run `python -S -m examples.llama_bench` from the repository root. This parses a
synthetic JSONL fixture using only the standard library. The expected medians
are 12,800 PP tokens/s and 320 TG tokens/s.

## Measure a local model

From the repository root, point the standard-library runner at a local executable and model.
Use a fresh output directory for each run.

```sh
python -m benchmarks.llama_cpp.runner --bench /path/to/llama-bench --model /path/to/model.gguf --out build/initial
```

The runner checks the installed help, forces offline execution on CUDA0, records
`raw.jsonl`, `stderr.log` and `process.json` (including local paths), and checks
token counts, repetition counts and tokens/s against nanoseconds. Keep those files local.
The two-line [synthetic sample](sample.jsonl) is for parser tests only.

## Reproduce the experiment

Run from the root of a source checkout. The wheel contains the library.
The following commands use the scripts and data in this checkout.

1. With CPython 3.13.13 in a fresh virtual environment, run
   `python -m pip install . -r benchmarks/llama_cpp/requirements.txt`.
   The reference run used HypONIC 0.2.0 from this tree, NumPy 2.5.5,
   Optuna 5.1.0, psutil 7.2.2, nvidia-ml-py 13.620.70 and Matplotlib 3.11.2.
   These dependencies are isolated from the core package.
2. Download the pinned GGUF and compatible b13368 binaries linked below. Verify
   the digests before running, extract the runtime libraries beside the executable,
   and check `llama-bench --version` and `llama-bench --list-devices`. The reference
   requires one device named CUDA0. A different host may produce different results.
   Use the vendor terms for the runtime and the model card for the weights.
3. Substitute your local paths for `BENCH` and `MODEL` in the commands below.
   Reserve the GPU for the experiment and use a new directory for changed inputs.
   The experiment and transfer commands share one output directory.

```sh
python -m benchmarks.llama_cpp.measure --bench BENCH --model MODEL --out build/pilot
python -m benchmarks.llama_cpp.experiment --bench BENCH --model MODEL --out build/reference
python -m benchmarks.llama_cpp.transfer live --bench BENCH --model MODEL --out build/reference
python -m benchmarks.llama_cpp.report --directory build/reference
python -m benchmarks.llama_cpp.plot --directory build/reference
```

To rebuild only the checked-in reports and figure from CSV, skip downloads and GPU
access. Run these commands after installing the Python dependencies.

```sh
python -m benchmarks.llama_cpp.report
python -m benchmarks.llama_cpp.transfer replay
python -m benchmarks.llama_cpp.plot
```

Only the two CSV tables and derived reports and figure are shared. Point IDs
index the deterministic [grid](protocol.py) from zero. Point −1 denotes default.
For confirmation and transfer, the seed column is a repeat index from 0 to 2.
In the search rows, elapsed seconds are cumulative for that method and seed.

## Reference environment

- [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368),
  commit `7b923e60af99239b876f33c192b736623ab573cf`, x64 Release, Clang 22.1.8.
  The [release workflow](https://github.com/ggml-org/llama.cpp/blob/b13368/.github/workflows/release.yml)
  builds the CUDA module with `GGML_CUDA=ON GGML_BACKEND_DL=ON GGML_NATIVE=OFF GGML_CPU=OFF LLAMA_BUILD_BORINGSSL=ON GGML_CUDA_CCCL_VERSION=v3.4.3`.
  CPU kernels ship separately in the binary archive.
- SHA-256 for `llama-b13368-bin-win-cuda-12.4-x64.zip` is
  `3295675782a69300436556f588fc56c3bd09200c6c9a259aca1114c0bcd56654`.
  For `cudart-llama-bin-win-cuda-12.4-x64.zip` it is
  `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6`.
- [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67),
  [Q4_K_M weights](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf), Apache-2.0, SHA-256
  `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
  Use the file digest for identification. The build prints a rounded model class of `qwen2 1B`.
- Ryzen 7 7735HS (8 cores, 16 threads), 15,608 MiB RAM, GeForce RTX 4060 Laptop GPU
  (8,188 MiB reported by NVML), CUDA 12.4, driver 617.14, AC power, balanced plan.
  Clocks were not pinned. No executable, runtime libraries or weights are distributed here.

One initial default run took 2.034 s including process startup. The medians of
three repetitions were 18,545 prompt tokens/s (14,088–19,387) and 361.5 generated
tokens/s (354.9–367.4). [llama-bench](https://github.com/ggml-org/llama.cpp/blob/b13368/tools/llama-bench/README.md)
times a 256-token prompt (PP) and 64-token generation (TG) independently at depth zero.
These synthetic tests exclude tokenization and serving overhead. TG starts with an empty
context. A server test must measure real prompt lengths, time to first token, inter-token
latency, queueing and concurrency separately.


For a cross-check, a direct invocation and the runner used identical argument
lists. Recomputing both medians from the direct nanosecond samples exactly matched
the parser. Separate direct and wrapped executions yielded PP 19,787 vs 21,179 and
TG 363.7 vs 367.6 tokens/s. These are independent timings subject to run-to-run noise.

## Selection protocol

Freeze the weights above, f16 K and V, zero initial depth and three samples per test.
Maximize median TG at **PP ≥ 10,000 tokens/s, RAM ≤ 2,048 MiB, VRAM ≤ 3,072 MiB**.
These are experimental guardrails set after the initial default and boundary checks.
Use PP256 and TG64 for selection. Reserve PP1024 and TG128 for transfer.
The build rounds each context to a multiple of 256 (256/256 and 1024/256).
It clips the requested batches separately for PP and TG. The runner checks the actual
context, batches, layer offload and attention mode in verbose output.

The 96 CUDA settings cross 2/4/6/8 threads, 24/25 GPU layers, Flash Attention off/on
and six (batch, microbatch) pairs of (64,64), (128,64), (128,128), (256,64), (256,128),
(256,256). Larger batches collapse on the selection workload. Default uses automatic
offload and attention, 8 threads here and requested 2048/512. It is a separate control
even if its short-workload behavior matches a grid point. A CPU-only grid fixes zero
offload and omits the attention knob. It is outside this CUDA comparison.

Use the child's resident memory (psutil) and total device memory in use (NVML).
Background GPU allocations count against the cap. Sampling may miss brief spikes.
Missing peaks disqualify an attempt. These observed limits do not guarantee that a
server can handle the same workload.


## Run identity

Each live session checks the binary revision, model hash and single CUDA device,
then runs a default PP/TG smoke test before scoring. The local manifest binds the
observed GPU, driver, CPU, default threads, executable, adjacent shared libraries,
package versions and protocol. Keep the unpacked distribution together. Libraries
loaded from other directories are outside this check. A changed or missing manifest
requires a new directory. Keep the device fingerprint and raw logs local.
Custom reports and charts read the machine label from the run directory.
The original published measurements use [reference metadata](reference.json).
Joint replay checks the source CSVs, host, round count, order and protocol on
every run. Use a fresh directory for older manifests without machine metadata.

With the reference dependencies, run the following stricter offline checks.
They regenerate proposals from the recorded feedback and compare them with
the saved paths. Ordinary replay checks structure, budgets, selected minima
and input digests without rerunning the optimizers.

```sh
python -m benchmarks.llama_cpp.report --verify
python -m benchmarks.llama_cpp.compare_grid verify
python -m benchmarks.llama_cpp.sensitivity verify
```

## Failure handling and calibration

After installing `benchmarks/llama_cpp/requirements.txt`, run
`python -m benchmarks.llama_cpp.measure` with the same three arguments and a
different output directory for a shuffled three-point pilot alternating with defaults.
The live protocol requires a single visible physical NVIDIA GPU and the pinned model.

The process holding a SQLite write lock in the user temporary directory serializes
cooperating sessions. Keep other GPU workloads idle. Each attempt starts a fresh
process. On timeout (30 s) or interruption the wrapper kills and waits for the
direct child. Before continuing it waits up to 5 s for device usage to return
within 128 MiB of the preceding baseline, stopping if release cannot be verified.
Inspect the GPU and any orphaned processes manually after an abrupt host failure.

A local start record precedes launch. An atomic result stores the request, process
and attempt time, status, median and range, and memory samples. Reusing the same
directory reconstructs completed IDs. An unresolved ID stops the session, and a
new ID always costs a new measurement, including for duplicate settings. Failures
include OOM diagnostics, other nonzero exits, timeouts, parse errors and missing
memory. A failed trial consumes its attempt and elapsed time.

A background thread polls every 10 ms plus scheduling and API overhead. It uses
peak working set where available, otherwise sampled RSS, and NVML device-wide
used memory. Phase times use stderr receipt timestamps from benchmark start to
warmup (model/context setup) and from warmup to the first timed iteration.
They are approximate. The build warms up one full prompt and one generated token.
Steady time sums the six reported durations. Process wall time includes startup,
logging and teardown. Flag instability if a control fails or the range of control
TG medians exceeds 10% of their median.


## Search comparison

The pilot alternated three defaults (TG 350.1–377.8 tokens/s) with three randomly
chosen settings. It cost about two seconds per process. We chose a small comparison
with 10 and 20 calls per seed, reserving separate measurements for confirmation.
The two budgets are prefixes of one run per method and seed (11, 29, 47).
Seeds identify runs. Initial points differ between libraries.

- HypONIC Random samples without replacement. HypONIC IWPSO uses a population
  of five. Optuna TPE has five startup trials. All three choose indices on the same
  four axes (including an ordered list of six batch pairs). TPE uses integer
  suggestions. HypONIC uses discrete choices. This parameterization can affect the search.
- Each method proposes five settings before feedback. Execute them serially,
  then tell in proposal order. Minimize negative median TG, assigning zero to
  failures and infeasible trials. Charge and remeasure every duplicate.
- Shuffle the nine runs at each generation (seed 741). Insert a default control
  before every three blocks, then one final control. The search clock sums optimizer
  construction, ask, measured attempts and tell. Include startup, failed calls, memory
  release checks and parsing. Exclude shared preflight, interleaved runs, controls,
  report I/O and independent validation. The equal-time comparison takes completed
  observations by the shortest final search clock, even partway through a batch.
- Freeze the first highest feasible TG at each checkpoint. Remeasure each unique
  choice, default and all eight points of a reduced grid in three shuffled rounds
  (seed 852). This grid fixes full offload, crosses 2/8 threads with 128/128 or
  256/256 batches and both attention modes. It provides a local reference only.
  Use the median of process medians and require all three to pass. Time to 95%
  of the best confirmed grid TG is a retrospective search diagnostic. It does
  not establish that the individual hit would repeat.
- Sample size is three runs per strategy on one host. Confirmation of a shared
  candidate is reused for every appearance of that ID. Do not treat checkpoints,
  repeats or shared candidate scores as independent evidence of superiority.

From a checkout with the reference dependencies installed, run
`python -m benchmarks.llama_cpp.experiment` with the same three arguments used by
the runner and a fresh output directory. Rebuild the [short report](results.md)
with `python -m benchmarks.llama_cpp.report --directory build/reference`, substituting
your output directory. Omitting the directory uses the checked-in measurements.


## Combined prompt and generation

After the search and transfer, run
`python -m benchmarks.llama_cpp.joint live --bench BENCH --model MODEL --source build/reference --out build/joint`.
The source contains both throughput CSVs and its local manifest. The new directory
holds independent shuffled rounds (seed 7142). Three fresh processes per unique
finalist and default each run three repetitions of PG256+64 and PG1024+128.
Separate prompt and decode tests are disabled in these processes. Rate columns
come from the earlier PP/TG panels. Eligibility requires the original short and
target checks plus valid memory readings in the joint run. Cost includes the
20-call search and its three short checks. Additional evaluation is experimental
overhead. Payback is the ceiling of this cost divided by the positive difference
in median combined durations. The initial benchmark ranks points by TG.

Run `python -m benchmarks.llama_cpp.joint replay` without a GPU to rebuild
[joint.md](joint.md) from [joint.json](joint.json) and the frozen CSVs.
Use `--source` and `--out` for another run.

## Transfer and break-even

Keep all final 20-call selections, including any that failed on fresh short runs.
Re-evaluate their unique IDs and default on PP1024 and TG128 in three new shuffled
rounds (seed 963), with identical limits and no retuning. Run
`python -m benchmarks.llama_cpp.transfer live` with the same arguments and output
directory as the search. Rebuild the [transfer report](transfer.md) using
`python -m benchmarks.llama_cpp.transfer replay` from the saved [measurements](transfer.csv).

For one resident model and repeated work of fixed size, approximate seconds by
`prompt_tokens / PP + generated_tokens / TG` using each profile's confirmed medians.
Divide one run's search seconds plus its three short rechecks by the estimated
positive savings per request and round up. A selected point must pass all three
short checks and all checks for the profile being priced. The research-only controls,
grid and transfer measurements are accounted for separately. The formula assumes
zero queueing and independent PP/TG rates. It cannot predict actual serving latency.


## Independent latency searches

The [workload comparison](grid.md) uses [two measured passes](grid.json).
This experiment starts new searches on each length. It is separate from the
transfer test in which only the original finalists were eligible.

Run `python -m benchmarks.llama_cpp.grid live --bench BENCH --model MODEL --out build/panels`.
Use `python -m benchmarks.llama_cpp.grid replay` to regenerate the checked-in
report, or pass `--out build/panels` for local measurements.

- Each pass has 64 candidates in shuffled order and nine default controls.
  Two workloads share each process, with their order reversed between passes.
  Each result is the median of three combined repetitions.
- Cross two thread counts (2 and the host default, or 1 and 2 when the default is 2),
  24/25 layers, Flash Attention off/on and eight batch pairs in [grid.py](grid.py).
  The original short search uses four equal effective batch/microbatch sizes
  (64, 128, 256, 320). The [expanded search](sensitivity.md#short-grid-size)
  also includes effective 256/64 and 320/256. Requested 512/512, 1024/512
  and 2048/512 all give 320/320 here. We keep the last one. Candidate 63
  matches the observed default on both profiles. IDs here and in the throughput
  benchmark belong to different grids.
- PG256+64 and PG2048+16 minimize duration directly. The extra limited scenario
  applies a 900 MiB device-wide observed cap to the same long-workload rows.
  This cap was set from pilot measurements before the two passes. It applies to
  the peak across **both** workloads in a process. It simulates a smaller budget,
  so it cannot establish that the model fits on a 900 MiB device. All nine default
  observations must meet the cap for a default comparison.
- A missing peak or failed subprocess invalidates a complete table. Inspect the
  local record before rerunning in a new directory. No missing value is imputed.
  The second-pass minimum is an observed reference and may itself contain noise.


### Matched profile order

In the two grid passes, profile order depends on ID parity and pass number.
Moving from 512/256 to 512/512 changes both microbatch and order in each pass.
The last column of the matched-settings table averages over the two orders.

The [separate control](control.md) holds order constant within each block.
It compares IDs 28 and 29 with default in four shuffled blocks (seed 8261),
running the short profile first in blocks 1 and 4. This exploratory check
uses [12 separate processes](control.json) outside all optimizer budgets.

```sh
python -m benchmarks.llama_cpp.control live --bench BENCH --model MODEL --source build/panels --out build/control
python -m benchmarks.llama_cpp.control replay
```

For local replay pass the same `--source` and `--out` as for collection.

## Search strategies on measured tables

The [strategy comparison](comparison.md) uses HypONIC Random, GA, PSO, IWPSO
and Optuna TPE. TPE-1 gets feedback immediately and TPE-5 after five calls.
Both use five startup trials. Population size is five. The four search coordinates
are indices for threads, layer count, attention and the ordered batch pairs.
The encoding can influence performance.

Run these commands after collecting the two workload passes.

```sh
python -m benchmarks.llama_cpp.compare_grid search --source build/panels
python -m benchmarks.llama_cpp.compare_grid live --bench BENCH --model MODEL --source build/panels --out build/checks
python -m benchmarks.llama_cpp.compare_grid replay
```

Search uses only the first-pass table. The [choices](choices.jsonl) record seeds
0–49, proposals and selected IDs at 10 and 20 calls, plus 50 on the larger grid.
Select the first minimum eligible duration. Charge repeated accesses even though
the lookup returns a fixed value. A memory violation receives a 30,000 ms penalty
in the optimizer and cannot win. Each eligible process completes within 30 s.

Score those IDs on pass two. The [live checks](checks.json) cover only the
prespecified seed 0 at 20 calls. They use three shuffled rounds and a new default
control per round. Each workload uses a separate selection. Eligible points for
the limited task must satisfy its cap in all three checks. Shared picks use the
same fresh measurements. Search seeds measure algorithm variability conditional
on the table. They are not independent replications of the GPU measurements.

The last command rebuilds the checked-in report. Pass `--source build/panels
--out build/checks` to replay a local experiment.


### Sensitivity to initialization and measurement noise

The [20-call analysis](sensitivity.md) keeps the original scores unchanged. For example,
on the reference short workload all six TPE-5 misses involve ID 59. Its score was
205.24 ms on pass two and the fresh median was 189.98 ms. Replacing just this
observation would favor methods that selected it. Report both measurements.

Run `python -m benchmarks.llama_cpp.sensitivity replay` with the [saved picks](sensitivity.json).
The `search` mode recomputes them. Pass `--source build/panels --out build/checks`
after collecting a local comparison. This exploratory analysis reverses the two
passes and separately enqueues the same initial five points for TPE-5 as for
GA, PSO and IWPSO. It charges the entire initial batch. The resampling unit is
a search start on fixed tables. The long and limited tasks share process timings.
Use the ranges across fresh processes to inspect hardware variation separately.

## Using a fixed budget

[Budget results](budget.md) compare three changes. For the stationary replay,
reserve the first of 20 calls for ID 63. Keep the distinct points among the first
19 proposals in their original order and spend freed slots on a uniform sample
without replacement from the remaining IDs. This is a hybrid baseline. It does
not change optimizer feedback or use cached timings as fresh observations.

For noisy selection, pool the six seed-0 lists on the training pass. For each task,
remeasure default and the two fastest eligible alternatives. Use the median of
three new process medians, then inspect the selected ID on the separate second
pass. Rechecks cost extra and overlapping candidates share measurements. The pooled
choice has access to 120 list slots per task. The cost table separates the
union of IDs used, both full passes with controls and fresh checks. Each
process runs both profiles, so adding per-task seconds double counts work.

Finally, compare eight isolated processes against one grouped process with the
same settings and tests, fixing batch and microbatch at 256. Grouping changes
execution order and warm state. It cannot provide per-candidate peaks, so keep
individual processes for memory checks. The [data](budget.json) include both
the repeated finalists and grouped observations.

```sh
python -m benchmarks.llama_cpp.budget live --bench BENCH --model MODEL --source build/panels --out build/budget --comparison build/checks/comparison.md
python -m benchmarks.llama_cpp.budget replay
```

For local replay, use the same `--source`, `--out` and optional `--comparison`
as in the live run. By default the budget report looks for `comparison.md`
in its output directory. Reports use relative paths to the protocol and local
files. Missing targets and files on another drive appear as plain text.

## Warm server workload

The [serving report](serving.md) measures completed requests per second on
[24 dispatch notes](dispatch.jsonl). These original English examples and their
six-digit answers are available under the project's MIT license. This is a
short, deterministic extraction task. It does not measure general chat quality.

Use `llama-server` from the same directory and build as `llama-bench`. The live
command uses the model, preflight checks and private journal described above.

```sh
python -m benchmarks.llama_cpp.serving live --server SERVER --bench BENCH --model MODEL --out build/serving
python -m benchmarks.llama_cpp.serving replay
```

The replay uses [per-request measurements](serving.json) and the standard
library. Add `--out build/serving` to replay a local run. A local server binds
to loopback with an ephemeral API key. It uses two slots of 2048 tokens each,
prompt caching disabled, greedy decoding and at most 12 generated tokens.
The client sends the note in Qwen's chat format. It compares trimmed output
with the stored answer and verifies token counts against the final stream event.

Server protocol v2 binds the effective settings, command options, request and
input corpus to the run. The reference v1 measurements were retained after
checking all 15 original logs against those settings. Start a new directory
for local v1 runs.

The five fixed settings are server default, the first-pass grid picks for
short, long and limited workloads (31, 29, 27) and a partial-offload control
(11, identical to 27 except for the output layer). The IDs refer to the
[latency grid](grid.md). This tests whether settings transfer to serving.
The server workload has no adaptive search.

Each of three rounds shuffles the settings and uses one common permutation of
the notes. Each process receives two warm-ups. Two client workers then take the
next note as soon as a request finishes. Each request opens a new connection.
Throughput includes the final drain. TTFT runs from request dispatch through
the first nonempty fragment, including connection setup. Use the nearest-rank
95th percentile in each round. Rank by median throughput across rounds, requiring
100% exact answers, p95 at most 80 ms, process memory at most 2048 MiB and
device memory at most 1536 MiB in every round. Memory includes startup and
warm-up. A timeout, incomplete stream or missing measurement invalidates the run.
