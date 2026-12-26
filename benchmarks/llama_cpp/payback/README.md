# Does tuning a local order extractor pay back?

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
  The same input order is shared within a block. All four families are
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
