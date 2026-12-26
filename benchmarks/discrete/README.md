# Finite search under a small budget

The [development report](development.md) uses previously explored data. The
[transfer protocol](protocol.json) fixes the method, budgets, models and decision
rule before collecting new timings. These comparisons minimize a loss.

| Case | Candidates | Source of feedback | Scoring |
|---|---:|---|---|
| Tree depth | 11 | Five-fold accuracy on 70% of each synthetic dataset | Exact sweep and fit count |
| RouterBench | 688 | Original Ridge grid on validation | Original quality floor and cost cap on validation |
| Short PG | 32 | First measured pass | Second pass |
| Long PG and long PG with cap | 64 | First measured pass | Second pass |

Continuous objectives retain the original optimizers and tests. The RouterBench
test set was previously inspected and is excluded here. We reuse the aggregate
validation grid from the original split. The hit deficit plus normalized cost
is the feedback. Both constrained rankings use the original tie rules. The
short/long grids use indices into the original eligible ID lists. The reverse
direction is a sensitivity check on shared measurements.

## Findings

[Paired comparisons and ablations](analysis.md) · [Success rates](success.svg)

- The primary comparison saturated. With 20 unique calls on a 24-point grid,
  local and TPE-5 each succeeded on all 50 starts on both capped workloads.
  Even Random reached 50/50 and 49/50. The observed difference of zero gives
  no evidence of the required improvement. Exact success probabilities for
  uniform sampling are 97.83% and 98.01% on these fixed tables. The narrow
  bootstrap interval at the ceiling does not establish equivalence.
  Retain the existing GPU baselines.
- At ten calls on uncapped long prompts, local reached 47/50 on SmolLM2 and
  49/50 on Qwen, versus 38/50 for TPE-5 on each. This secondary advantage
  did not extend to SmolLM2 decode, where local scored 13/50 versus 37/50.
  After 20 calls every local start selected ID 23 for that decode workload.
  Its single score changed from 232.94 to 244.47 ms between passes. This
  one timing accounts for all 50 misses. ID 23 matches the effective default.
  The [exploratory checks](analysis.md#exploratory-sensitivity-checks)
  rescore the same choices using default controls and compare fresh finalists
  within each block. These checks do not change the primary decision.
- In the live capped run, Random and TPE-1 shared the fastest confirmed
  SmolLM2 finalist (214.63 ms). Local and TPE-5 shared the fastest Qwen
  finalist (346.36 ms). Default was faster in both cases but exceeded both
  memory limits. The three fresh blocks show considerable timing variation.
- Qwen returned the correct code for 108 of 108 measured requests across
  three settings. SmolLM2 returned 14 of 144 across four. A higher completion
  rate alone is a poor criterion for this extraction workload.
- On the development grid, discrete GA gained three capped hits out of ten
  with the full uniqueness policy at 20 calls. Adding local slots lost two relative
  to both components. The hybrid has no consistent advantage in these data.
  The [slot counts](analysis.md#where-the-proposals-came-from) separate
  rejected draws from fallback evaluations and external replacements.
  For the 11 tree depths, a full sweep already reaches the exact optimum.

All runs used the planned models, caps, profiles, starts and budgets. The
318 measured processes took 1,335.94 seconds combined, excluding compatibility
checks and offline search. The 2,400 table searches reuse two panels per
model. Only seed 1000 incurred live search costs. Results apply to these
specific models, workloads and one GPU. Local, discrete GA and memetic
remain opt-in methods. To rebuild the statistical tables and chart after
replaying the transfer report, run `python -m benchmarks.discrete.analysis`.
Run `python -m examples.memetic` to see the hybrid and both components
on a small two-basin function.

## Search protocol

Seeds 0 through 9 each get one common uniform start without replacement
(Python Random, seed + 3107). All methods see the same start in the same order.
Population and TPE startup sizes are 10 on RouterBench and 5 on PG. TPE-1 gets
immediate feedback. TPE without a suffix gets one batch at a time. Every other
method waits for the full batch. Budgets are prefixes of one trajectory.
The original [M6 paths](../llama_cpp/comparison.md) use different starts and
a constant penalty. They are kept separately.

- In the raw arm every proposal costs a call. Random samples without replacement
  in both arms. Local search naturally prefers unseen neighbors. In the unique
  arm a collision invokes the shared sparse uniform sampler. Optuna marks an
  unsent proposal failed and receives the measured response on an enqueued
  replacement. HypONIC repairs the candidate before accepting feedback.
- The limited task supplies the positive excess over 900 MiB to every method.
  Feasible values use the same negative monotone transform. The fixed control
  substitutes 30,000 ms for a violation. Only feasible choices can win. Ties
  go to the first trial. Failures never win and remain in the denominator.
- The extra rows change one aspect at a time. Compare balanced vs common starts
  (externally supplied, separate from the public startup option)
  for local, fixed vs graded excess for local, rank_ga vs ga for selection,
  no_cross and no_mutation vs discrete_ga for variation, and memetic vs both
  components for the two local slots per five. Uniform repeats the Random
  baseline with the same start to control for uniform filling.
- [Trajectories](paths.jsonl) store indices, repair positions, cumulative
  optimizer microseconds and the sum of observed attempt seconds. Each ID
  counts as a call including duplicates. The tables have no cache hits or
  failed measurements. PG total time estimates serial cost from the stored
  first-pass attempts plus measured coordinator time. Each fixed PG horizon
  is the call budget times the training panel's median attempt duration.
  Count complete batches up to the end of each saved trajectory. The
  RouterBench development table reports coordinator overhead alone.
  The matched-time analysis also prices each call from the corresponding
  validation sweep increment, with shared horizons of 10, 50 and 200 ms.
- The original `cpu_us` fields are historical elapsed times. The comparison
  uses [three shuffled replays](timings.jsonl) of the same decisions. At
  each completed batch take the median cumulative coordinator wall time
  (microseconds, excluding the callback). The next proposal is built on ask.
  This removes look-ahead work from shorter budgets. Timing includes
  scheduling delays. Wall budgets are exploratory and machine-specific.

## Selection and independent check

At 20 unique calls on the capped long profile, local and discrete GA each
hit the 5% target in 8 of 10 starts, hybrid and TPE-5 in 6. With the passes
reversed, local hit 9 times, discrete GA 6, hybrid 8 and TPE-5 6. We selected
local for the new measurements because it matches the best forward result
among these three candidates and needs no genetic operators. This is a
development choice. The primary comparison on each new model is local versus
batched TPE under the same uniqueness rule. Pair by seed, resample entire
seed pairs 20,000 times and report percentile limits separately for each model.
All other contrasts are exploratory. Each model needs a gain of at least five
percentage points and a positive lower bound to recommend a change.

## Reproduction

Use the [reference dependencies](../llama_cpp/requirements.txt) with Python 3.13.
The first three commands use saved observations and require no network or GPU.

```sh
python -m examples.finite_replay
python -m benchmarks.discrete.development replay
python -m benchmarks.discrete.development verify
python -m benchmarks.discrete.trees
python -m benchmarks.discrete.development export --router build/routerbench
python -m benchmarks.discrete.development search
python -m benchmarks.discrete.clocks
python -m benchmarks.discrete.development replay
python -m benchmarks.discrete.analysis
```

The verify command regenerates all decisions and replacement positions,
leaving the recorded timings intact. The optional export reads the existing [RouterBench](../routerbench/README.md)
validation journal and verifies its binding to the original split. The search command
replaces the development paths. Run clocks after changing any source panel
or path file, then rebuild both reports. Regenerating clocks takes several
minutes and changes the saved elapsed times. The tree sweep uses the same 20 data seeds
and five folds as the depth comparison. The journal replay reserves charges for
five fits per candidate and reconciles the unanswered trial before continuing.


## Transfer to new models

[Transfer report](transfer.md) · [SmolLM2 observations](smol.json) · [Qwen observations](qwen.json)

The pinned [SmolLM2 360M](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/tree/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec)
and [Qwen2.5 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9)
Q4_K_M files are listed as Apache-2.0. The protocol records file hashes,
revisions and layer counts including the output layer. The checked-in data
contain no weights, executables, device UUIDs or raw server logs.

The following commands run sequentially with one CUDA device. Place the two
files under `build/m65` and use the [M6 binary build](../llama_cpp/README.md)
under `build/m6/cuda0`. Use the same `--models`, `--bin` and `--out`
directories across commands. A session binds the local device, driver, runtime
libraries, model and executable hashes. A changed identity or interrupted process
requires inspection and a new directory. The time limit is one hour per model
per collection command.

```sh
python -m benchmarks.discrete.transfer
python -m benchmarks.discrete.live
python -m benchmarks.discrete.server
python -m benchmarks.discrete.report --collect build/m65/results
```

For offline use run `python -m benchmarks.discrete.report`. Add `--verify`
to regenerate all proposals from first-pass or live feedback. Collection checks
phase inputs, logs, settings and raw medians before writing any public files.
[Phase checksums](evidence.json) bind each export to a model, session and
preceding phases. Offline validation detects accidental mixing. Checksums do
not authenticate a coordinated rewrite of both measurements and checksums.

- The compatibility run checks automatic offload, default threads and Flash
  Attention. A separate pair of calibration processes fixes the cap halfway
  between the peak device-wide MiB for ID 0 and default, rounded down.
  This creates pressure on the grid while accounting for different model sizes.
  Peaks include both profiles and other device allocations.
- IDs iterate over threads (2 and host default), offloaded layers (all except
  output and all), Flash Attention (off/on) and requested pairs 128/128,
  256/128 and 2048/512. The 24 combinations remain distinct after clipping
  at 1560 and 224 tokens. Each process runs PG1536+24 first, then PG128+96.
  Order is constant across settings. The unmodified default is run before
  each eight-point block and once at the end.
- For each model the first measured pass provides the training observations.
  All 1,200 trajectories and both picks per trajectory are saved before pass
  two starts. The capped task uses the long profile and supplies positive
  excess over the device limit. Uncapped tasks see only their own durations.
- One live start per method repeats the capped search with new processes for
  each of the 20 proposals. A failure is logged with its status. The report
  rejects incomplete measurements. All distinct selections for this seed
  and mode at both budgets share three shuffled confirmation blocks. Reported
  search times exclude those blocks. The sum of per-method checks can exceed
  physical time because several searches can select the same ID.
- The [12 new notes](notes.jsonl) each contain one collection code. For each
  default or selected final live setting, three fresh servers render their own
  chat templates. Each round uses two warm-ups and 12 scored completions with
  two clients. Responses are greedy, capped at 12 tokens and checked against
  the expected six digits after trimming whitespace. Reaching the token limit
  still counts as a response. Time to first content is measured by the client.
  The original series retains only exact-match flags. New server runs store
  the SHA-256 digest of the trimmed UTF-8 reply and the stop reason. Use a
  fresh output directory for the new format. The collector does not mix
  response formats within a series.
