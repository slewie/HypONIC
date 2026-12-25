# Local llama.cpp throughput benchmark

From the repository root, point the standard-library runner at a local executable and model.
Use a fresh output directory for each run.

```sh
python -m benchmarks.llama_cpp.runner --bench /path/to/llama-bench --model /path/to/model.gguf --out build/initial
```

The runner checks the installed help, forces offline execution on CUDA0, records
`raw.jsonl`, `stderr.log` and `process.json` (including local paths), and checks
token counts, repetition counts and tokens/s against nanoseconds. Keep those files local.
The two-line [synthetic sample](sample.jsonl) is for parser tests only.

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
