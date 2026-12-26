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
  for local, fixed vs graded excess for local, rank_ga vs ga for selection,
  no_cross and no_mutation vs discrete_ga for variation, and memetic vs both
  components for the two local slots per five. Uniform repeats the Random
  baseline with the same start to control for uniform filling.
- [Trajectories](paths.jsonl) store indices, repair positions, cumulative
  optimizer microseconds and the sum of observed attempt seconds. Each ID
  counts as a call including duplicates. The tables have no cache hits or
  failed measurements. PG total time estimates serial cost from the stored
  first-pass attempts plus measured coordinator time. At each budget the
  shortest matched time includes whole batches, even when a faster method
  can finish more proposals. RouterBench replay measures coordinator overhead
  only. The recorded time is specific to this run.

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
The first two commands use saved observations and require no network or GPU.

```sh
python -m examples.finite_replay
python -m benchmarks.discrete.development replay
python -m benchmarks.discrete.trees
python -m benchmarks.discrete.development export --router build/routerbench
python -m benchmarks.discrete.development search
```

The optional export reads the existing [RouterBench](../routerbench/README.md)
validation journal and verifies its binding to the original split. The final
command replaces optimizer timings. The tree sweep uses the same 20 data seeds
and five folds as the depth comparison. The journal replay reserves charges for
five fits per candidate and reconciles the unanswered trial before continuing.
