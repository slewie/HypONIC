# Does tuning a local order extractor pay back?

**Keep the default for this workload.** The [offline report](data/results.md)
projects 1,541.60 seconds for 32,000 orders without search. Following the
decision rule after search costs 1,578.54 seconds including 36.947 seconds
of sunk search time. Both figures exclude shared checks. Deploying ID 11
would cost 1,483.92 seconds including the search. Mean paired savings of
3.60% fall below the 8.10% threshold. The [chart](data/windows.svg) shows how the result varies
by block. Neither the hand setting nor the Optuna TPE pick recovered its cost.

Two workers submit purchase documents to one local service before a warehouse
import. The sole GPU is unavailable for imports while tuning. Each second of
search costs one second of service time. This is a reproducible synthetic
capacity-planning scenario. No customer data or production traffic is used.

## Registered workload

* Use the [pinned Qwen2.5-0.5B-Instruct Q4_K_M and CUDA build b13368](../README.md#original-generation-benchmark)
  with the [existing server isolation and cache controls](../serving.py).
  The model is Apache-2.0 and llama.cpp is MIT. Users supply both separately.
  The original generator and synthetic documents are covered by this repository's MIT license.
* Each wave has 16 short notes (two lines of goods) and 16 manifests
  (24 lines), targeting 60–150 and 280–650 prompt tokens respectively.
  The hard input bound is 2,036 tokens per slot. Record actual token counts.
  Two closed-loop clients fill the two slots, with no external queue.
  The grammar specifies eight digits. The model must recover the exact
  purchase order number despite other numeric fields. Any wrong, truncated,
  timed-out or incomplete answer disqualifies a run. A single wrong key can
  join an order to the wrong record. Warm-up uses two separate documents.
* Calibration, tuning and acceptance use different document templates and ID
  ranges. Each acceptance block has new documents and new processes.
  Each client gets the same sequence within a block. All four families are
  defined in [scenario.py](scenario.py). No acceptance measurements enter selection.
* The service target is nearest-rank p95 of at most 150 ms to first nonblank
  content and 350 ms to completion in each wave, including local dispatch.
  These design limits allocate under 0.15 s for acknowledgement and another
  0.20 s for a short answer. The first limit allows roughly three times the
  [previous short-note default](../serving.md) for longer prompts.
  Retain its 2,048 MiB server RAM and 1,536 MiB whole-device VRAM limits
  to leave room for the rest of the application. Sampled peaks are estimates.
* One deployment window processes 100 such waves (3,200 orders). The planning
  horizon is ten windows (32,000 orders), for example ten scheduled imports.
  Each window includes a process start, warm-up, service and shutdown. Price
  service by wall time for the concurrent wave. Extrapolation assumes a stable
  mix and rate. Report break-even in complete windows. No finite payback is
  claimed when the candidate saves no time per window.
* The incumbent uses default tuning flags. A hand setting uses two CPU threads,
  full offload, flash attention and a 256-token batch and microbatch. Both
  incur deployment costs. Neither requires a search. Charge tuning attempts,
  errors, execution and coordination even when returning to the incumbent.
  If the incumbent fails a required check, report feasibility and costs only.

## Limits and decision

Allow 120 s for calibration, 240 s for search and 300 s for acceptance,
including server restarts. Stop at a boundary on exhaustion and withhold a
recommendation for missing blocks. Each local run uses an exclusive GPU lock.
No external endpoint or running server is reconfigured.

Calibrate with three paired default runs interleaved with the hand setting.
Stop before tuning if the default is unusable or the largest paired relative
wave discrepancy exceeds 25%. A smaller change than the larger of 2% and
the median paired discrepancy is treated as unresolved. The 2% floor amounts
to two waves per window. The 25% cutoff rejects instability of a quarter of
the processing budget.

Use ordinary selection under a budget of eight evaluations including both
anchors. Compare Random, local and Optuna TPE in pairs of two. Use a single
fixed seed and the same observations within each method's paired proposals.
Measure each method live. Also reconstruct completed prefixes at 18 seconds.
No finalist repeats are reserved given the [earlier result](../../noisy/results.md).

Freeze all decisions and costs before six fresh acceptance blocks. Include
two default observations per block to check drift. Price the primary
comparison against the first labelled default. Repeat against the second.
Require exact answers and all limits in every block. Recommend switching only
when mean net savings exceed the calibration margin under both controls,
every leave-one-block-out mean clears that margin and each block has positive
savings. Otherwise retain a feasible incumbent. Report failures separately.
The primary comparison is ordinary local vs default at eight evaluations.
Other comparisons are descriptive. No configuration is applied to a live service.

## Calibration and clocks

The [calibration trace](data/calibration.json) records 288/288 exact measured
answers. Prompt lengths were 87–398 tokens and output was nine tokens
including termination. Default wave discrepancies were 5.97%, 9.89% and
8.10%. The locked margin is 8.10%. For example, the first two waves took
1,532.1778 and 1,623.6312 ms. The first delivered 32,000 / 1,532.1778 =
20.89 correct orders/s. Their absolute difference divided by the faster
time is 5.97%.

All clocks use elapsed milliseconds. Each worker sends a request immediately
after its preceding response closes. The queue clock starts at wave release
or that previous completion. Dispatch delay is sent minus queued. Server-side
waiting is included in first-content time and cannot be isolated here.
Content means the first non-whitespace chunk. Correctness requires a complete
uncached terminal event and exact equality, including whitespace. The wave
clock covers the client pool and both overlapping request sequences.
Cold time runs through readiness. Stop time includes teardown and the wait
for GPU memory to return to within 128 MiB of its initial reading. RAM is
the server process peak working set when available, otherwise sampled RSS.
NVML measures the entire GPU, including the initial allocation. The sampler
waits 10 ms between readings. A private device fingerprint prevents mixing
machines. Only model and software fingerprints and device specs are exported.

## Search

The [server options](https://github.com/ggml-org/llama.cpp/tree/b13368/tools/server)
yield 24 IDs in product order. Vary threads (2 or native), GPU layers (24 or
25), flash attention (off or on), and batch/microbatch (64/64, 256/256,
2,048/512). Only one combination represents the default (ID 23).
The hand setting is ID 10. Slots, context, cache, precision, model and grammar
are fixed. The smaller batches split the long manifests. Each process log
must confirm the requested settings.

The [search journal](data/search.json) contains eight actual process launches
per method. Order rotates randomly between pairs. All methods start with
23 and 10. Each pair is proposed before feedback. The objective is wave time
with a binary constraint, all ineligible observations tie below feasible ones.
Rank by elapsed time then lower ID. A failed trial stays charged. A duplicate
Optuna proposal gets FAIL before dispatch and its unseen replacement gets its
own trial. Each TPE audit pair gives the original ID and evaluated trial number.

TPE uses integer coordinates and two startup trials. Of eight evaluated
points, two were fixed starts, four were fresh TPE proposals and two were
uniform replacements (23 → 5 and 20 → 2). The winner, ID 20, was a direct
proposal. The first three round orders happened to match. The default's
wave took 1,460.68 ms for local and 1,862.81 ms for TPE. The archived audit
substitutes each other method's starting observations into a separate TPE
replay and stops at the first changed pair. Both replays diverge in the
fourth pair. This diagnostic assigns no outcomes to the changed proposals.

Each standalone cost includes the common preflight once, server wall time,
journal reservations and result writes, proposals, feedback and batch
checkpoints. New runs time each result and batch through its final durable
write. A separate local clock stores those charges and cumulative elapsed
time. Each restart consumes stage time for setup and replay. Standalone
search prices use the original setup once. Clock bookkeeping, replay,
final archive publication and validation are outside standalone prices.
Stage limits use active time through the last checkpoint and final scoring,
excluding idle time between invocations and archive publication. A missing
charge or unresolved attempt stops recovery. Start a new series for legacy
unsealed journals without a clock.

The 18 s view uses complete pairs only. It models an affordable
prefix and excludes the next pair even if a single call would fit.
When setup consumes the whole budget, the capped view charges the limit
and records zero evaluations. If setup fits but the first pair does not,
only setup is charged. Both cases retain the incumbent. Time comparisons
and whole-window thresholds use integer nanoseconds. For mean payback the
numerator is the charge times the block count and the denominator is the
sum of the gains. The full run still pays for all pairs. The 18 s prefix
is retrospective. No adaptive proposals fit as a complete pair. An empty
feasible set retains the incumbent
with sunk costs. Best IDs and the decision to stay are sealed before acceptance.

### Collection deviation

The original log check expected enabled flash attention for every explicit
setting. Eight of the first 24 launches correctly reported disabled attention.
Before measuring any acceptance inputs, the check was fixed to match the
requested flag. All 24 private process logs were verified again. Replaying
feedback gave identical proposals through the first six calls of each method.
Only TPE's last pair changed (15 and 8 became 1 and 2). The first 18 launches
and their charges were retained. All three final pairs were run again.
Consequently these are live service observations with replayed prefix
coordination and a break before the final round. No synthetic service times
were substituted. Drift across that break can affect the picks.

The archived run predates the cumulative clock. Its standalone charges
exclude the last write of each result and batch record. Those unmeasured
durations cannot be recovered individually. The archived stage totals
include these writes during collection.

The archived session requires the [correction record](data/correction.json)
and the [original final round and batch metadata](data/first_pass.json).
The offline report checks the pinned record, restores the first pass from
the common prefix and original statuses, and checks both digests and charges.
With `--audit` it also regenerates proposals from both histories. Fresh
uncorrected sessions use only the three stage files. Private server logs
are excluded, so checking the original log messages still requires local access.

The correction accounts for six discarded
launches (27.884 s of process and journal costs). Including the first pass,
search collection used 154.987 s of 240 s. This adds 120.398 s on the first
pass to 123.020 s on recovery, subtracting the first 18 process and journal
charges that recovery reused. The eight-call comparison prices a standalone
search with one preflight. It excludes the superseded pair for each method.

## Fresh processes and documents

The [acceptance trace](data/holdout.json) contains 30 launches in 101.367 s.
Each of six blocks uses 32 new documents shared by all settings. Reverse
the randomized launch order in the second block of each pair. A setting
chosen more than once is measured once per block. The two default labels
always get separate processes. The [process table](data/acceptance.csv)
includes each launch position, p95s, peak memory and clock components.
Counts distinguish returned answers, request errors and missing waves. A
missing memory reading disqualifies the deployment while preserving the
observed answers. Valid launches require at least two memory samples.
Rebuild it with the offline report below.

All 960 measured responses matched the reference. All processes met both
latency and memory limits. The local pick delivered 1.36 more correct
orders/s on average than the primary default, ranging from −0.24 to +2.46.
The second default itself ranged from −1.80 to +1.79 relative to the first.
The six paired blocks are the units of comparison. The documents within
a wave share one server. This tests a fresh template at the same concurrency
and mix. It does not establish transfer to a different load or device.

## Interpreting the costs

Local selected ID 11 (two threads, full offload, flash attention on, batch
2,048 and microbatch 512). TPE selected ID 20 (eight threads, full offload,
flash attention off, same batch sizes). Random retained ID 23. At 18 seconds
only the common pair fit for any method. All three kept ID 23.

With the mean time saved per deployment, local recovers the 36.947 s charge
in four windows (12,800 orders) against the primary default, or five
(16,000 orders) against the control. Against each reference one block has
no finite payback. The primary comparison still loses time in two blocks
at 32,000 orders. A single seed and one machine give no general ranking.

If the operator also pays for calibration and the 18 validation launches
of ID 11 and both defaults, the estimate rises to 14 or 16 windows
(44,800 or 51,200 orders). This allocates 36.278 s for calibration and
56.079 s in process and journal charges for those launches. At 32,000
orders even applying the pick would then lose 34.68 or 47.32 seconds.
The offline report also shows the cost of the full acceptance experiment
as a sensitivity check. Its shared costs are excluded from method rankings.

Only one wave was measured per process. If its duration increased by
57.67 ms (4.03%) for ID 11 while other timings stayed fixed, projected
savings against the primary default would disappear even with free
validation. Dropping each matched pair of forward and reversed launch
orders leaves mean net savings of 1.31–6.63% and 1.93–4.18%. These ranges
describe this single search and workload. The calibration margin is a
practical switching rule and carries no statistical significance level.

For example, the first block's primary default took 1,125.3179 + 123.5321
+ 100 × 1,485.9467 + 140.4550 = 149,983.975 ms per deployment. ID 11 took
151,755.569 ms. Over ten deployments the difference after search is
10 × (149,983.975 − 151,755.569) − 36,946.5935 = −54,662.5335 ms (−3.64%).
The [cost table](data/prices.csv) indexes blocks from zero. The chart
numbers them from one.

This example keeps pricing in the benchmark. The restart interval, client
mix, cost of downtime and acceptance criteria depend on the application.
The search uses the existing Study API.

## Reproduce the report

From the repository root, Python 3.10+ and the standard library suffice.
The following command verifies the recorded inputs, clocks, schedule and
selection chain and writes two CSV files, the chart and the report.

```sh
python -S -m benchmarks.llama_cpp.payback.report --out build/order-report
```

Open `build/order-report/results.md`. A missing stage or incomplete block
stops reporting. Use a fresh output directory to avoid stale reports.
For an independent replay of all proposals, install the pinned dependencies
below, omit `-S` and add `--audit`.

## Measure your own local server

Use a fresh environment with Python 3.13, the [pinned model and CUDA
build](../README.md#original-generation-benchmark), one available NVIDIA GPU
and at least three physical CPU cores. Supply the path to the executable
and the GGUF file. Replace the two paths below. Keep the same empty output
root for the entire series. Each step reads the sealed preceding stage.
The benchmark launches its own temporary localhost servers.

```sh
python -m pip install . -r benchmarks/llama_cpp/requirements.txt
python -m benchmarks.llama_cpp.payback.calibrate --server /path/to/llama-server --model /path/to/model.gguf --out build/orders
python -m benchmarks.llama_cpp.payback.search --server /path/to/llama-server --model /path/to/model.gguf --out build/orders
python -m benchmarks.llama_cpp.payback.holdout --server /path/to/llama-server --model /path/to/model.gguf --out build/orders
python -m benchmarks.llama_cpp.payback.report --audit --data build/orders --out build/orders-report
```

Stop if calibration fails. A completed checkpoint can be read again after
an interruption in an unsealed stage. An unresolved reservation or changed
device requires a new series. Keep the private journal, logs, binaries and
model outside published results. Use the same frozen settings throughout
acceptance. A new task, traffic mix or model requires a separate protocol.
