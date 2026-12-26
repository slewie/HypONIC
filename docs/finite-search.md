# Finite search

Pass `unique=True` to `Study` or `minimize` to evaluate each decoded configuration at most once.
Every axis must be a list, range or Choice. A tuple used as a single category belongs
inside a list. Top-level parameters follow space order. Equality uses the journal's
typed encoding, including nested mapping order, list versus tuple and boolean versus
integer. Merge hardware aliases in the workload adapter before constructing the space.

Optional `initial=[...]` supplies complete parameter dictionaries in order, truncated
by the budget. It can span batches. In unique mode a duplicate, even within a batch,
is replaced in the optimizer's own population before feedback. The fallback draws
up to eight times and then samples a free mixed-radix rank. It stores axis values
and visited points without building a Cartesian product. A final batch can be short.
An empty ask with `done=False` means replies or reconciliation are pending.

Random keeps its without-replacement policy with initial or forbidden points.
It stops after all allowed points have been issued. Set `replace=True` to
allow repeats in Random. Combining it with `unique=True` is an error.

Each issued slot counts against max_evals, including cache hits. Replaced proposals
do not create additional slots. The trial source records replacements as
`duplicate`. Only actual evaluations count in n_evals. A deterministic journal hit
costs zero. In unique mode `ask(repeat=True)` remeasures the last issued configuration
while the study is active (the first call issues the first proposal). This also
allows an explicit retry of a known failure. Each repeat consumes a slot and its
own confirmed charge. If a repeat displaces an unused proposal in a shortened
batch, that proposal moves to the end of the batch while budget remains.
Outside unique mode the flag only bypasses the cache.
An unknown attempt keeps its reservation and must be reconciled by ID. Redelivery
of an already settled ID makes no charge. Run `python -m examples.finite_search`
to compare cold and warm runs.


## Memory budget walkthrough

To make your own decision before seeing the results, try the
[short exercise](try-memory-budget.md).

Start with the [standalone script](../examples/memory_budget.py) and the
package from the same commit. In a clean checkout, use `git switch --detach`
with the full commit ID supplied for the run, then record `git rev-parse HEAD`.
Use a fresh virtual environment. From the repository root run

```sh
python -m pip install .
python -I examples/memory_budget.py
```

The example is a single file. You can also copy it outside the checkout
and run `python -I memory_budget.py` there. Isolated mode loads the installed
package. The example is distributed with the source checkout. Once the
corresponding 0.2.0 release is available, `python -m pip install hyponic==0.2.0`
can replace the source installation when using the matching script.

### Read the result

The [archived measurements](../benchmarks/discrete/smol.json) come from
[24 llama.cpp settings](../benchmarks/discrete/transfer.md) for SmolLM2.
The search minimizes median latency across three repetitions of a
1,536-token prompt with 24 generated tokens. Memory is the highest device-wide
usage observed while the process ran both profiles. The [sampler](../benchmarks/llama_cpp/measure.py)
waited 10 ms between readings, so it could miss shorter spikes.
The example rounds memory up to whole MiB, latency to the nearest
microsecond and the cost of each evaluation to the nearest millisecond.

- The original setting, ID 23, consumes the first slot. A local search tries
  19 more distinct settings. The 24-row grid exceeds this budget. With
  enough slots a full sweep checks every point.
- The first pass selects the fastest observed feasible setting. The second
  pass checks the frozen choice and baseline. There is no reselection.
- The search cost sums the [recorded attempt times](../benchmarks/llama_cpp/measure.py)
  (`cost_s`) for evaluated first-pass rows. Each attempt includes setup, the
  benchmark process running both profiles, waiting for memory release and
  parsing results. The process alone accounts for `wall_s`. Neither field
  measures how long this CPU replay takes.
- The second pass is already available in the archive and excluded from
  the search cost. Include the price of fresh checks for a live deployment.

The cap determines eligibility after measurement. Every trial consumes
a slot, including settings that exceed the cap. A live search on a device
with only the stated capacity could run out of memory during a trial.

| Cap | Trials over cap | Highest observed peak in search | Check for seed 42 | Interpretation |
|---|---|---|---|---|
| 737 MiB | 5/20 | 809 MiB | ID 9, 196.757 ms and 691 MiB on the second pass | The baseline needs 767 MiB. A speed payback comparison is undefined. |
| 800 MiB | 4/20 | 813 MiB | ID 11, 129.981 ms versus 134.625 ms for ID 23 | Both fit. Compare the projected savings with the cost of search. |
| 600 MiB | 20/20 | 809 MiB | No feasible setting visited | No winner or break-even estimate is reported. |

```sh
python -I examples/memory_budget.py --memory 800 --requests 20000
python -I examples/memory_budget.py --memory 800 --requests 100
python -I examples/memory_budget.py --memory 600
```

With a fresh 800 MiB run the reference search costs 62.797 s, including
61.801 s in benchmark processes. One pair of second-pass observations
gives an estimated saving of 4.644 ms per serial request. It takes
13,523 requests to recover the cost. At 20,000 requests the projected saving is
30.083 s. At 100 requests the search loses about 62 s. These estimates
assume stable latency and exclude deployment, queueing and concurrent
clients. A different pair of observations can shift this threshold even
on the same hardware.

### Resume and reuse

Choose a new SQLite file in an existing writable directory. Use the same
file for both processes. The CLI rejects temporary databases such as
`:memory:`. If another process holds the journal open, wait for it to
close and retry the same command.

```sh
python -I examples/memory_budget.py --journal run.sqlite --pause-after 7
python -I examples/memory_budget.py --journal run.sqlite
python -I examples/memory_budget.py --journal run.sqlite --run-id cached
```

The first process commits seven replies. The second restores them and
evaluates 13 new rows. Both parts together count as one search. The third
command starts a separate run and reuses 20 deterministic cached readings
at zero additional charge. A zero-cost replay does not erase the first
run's expense. Use a new file to measure the full cost again.

The cost and payback figures cover the entire current run ID, including
charges from before a pause. The first output line lists new evaluations
and cache hits for just this invocation. Reopening a completed run restores
its totals and makes no new calls. If the run contains cache hits, the
example also prices the same trials without cache for comparison.

For example, at 800 MiB a fresh run costs 62.797 s. If another run has
already evaluated the first seven rows, only 13 evaluations remain and
the new run costs 42.870 s. With all 20 rows cached, the new run costs
zero. A break-even count of zero means there is no additional search
expense to recover. The earlier run still carries its original charge.

Keep the version of NumPy, data, settings and memory cap unchanged when
resuming a run. Use a new run ID or file for a different configuration.
A planned pause leaves no pending work. An abrupt interruption can leave
an unknown outcome and an outstanding reservation. The example stops
in that case. In an external application, reconcile by `(run_id, trial.id)`
with a confirmed executor reply. Leave the reservation open if the outcome
is unknown. Reuse cached timings only for this deterministic table.

## Local search

`method="local"` defaults to unique proposals. Each batch explores unseen
one-axis changes in random order around the best measured point, then the
next best. Ties use the earliest trial ID. Singleton axes contribute no neighbors.
Related choices such as a batch and microbatch pair move together. If no evaluated
parent or neighbor is available, draw uniformly from remaining points.
`unique=False` permits a supplied start with duplicates and revisits after exhaustion.
Feedback enters the archive only once the entire batch has settled. Use
`trial.source` and `trial.parents` to inspect the moves.

Run `python -m examples.discrete_search` to see a move from an initial local
minimum of 2 through a worse neighbor to 0. On the example's second grid,
these are the best values with seed 18 and five proposals per batch.

| Start | 10 calls | 20 calls |
|---|---:|---:|
| Independent draws | 1 | 0 |
| Balanced axis permutations | 1 | 0 |

Balanced startup shuffles each axis independently and cycles through its
categories before repeating. Duplicate repair still applies. These two examples
illustrate the search mechanics and do not estimate average performance.


## Constraints and costs

```python
from hyponic import Measurement, Study

study = Study({"depth": range(1, 8)}, method="local", limits=(900, -0.95),
              scales=(100, 0.01), forbidden=[{"depth": 7}], seed=4)
result = study.run(lambda p: Measurement(10 - p["depth"], cost=2,
                       constraints=(700 + 50 * p["depth"], -0.96)))
assert result.best_params == {"depth": 4}
```

Each reading must be at most its limit. Pass a tuple, list or one-dimensional
NumPy array of integers or finite binary64-compatible floats. Python integers
retain their precision. Strings and booleans are invalid. Feasibility is decided
before scaling. A positive excess too small for binary64 gets the smallest
positive float for ranking. Overflow fails the measurement. Use a new run ID
for constrained journals created before this change. Older constrained cache
entries cannot establish the exact readings and are excluded. Negate both reading and threshold for
a lower bound. Equivalently pass signed residuals with limits of zero. Rank feasible
points by objective and other completed points by the sum of positive excesses
divided by the corresponding scales (default 1). Legacy numerical optimizers
receive a monotone negative score for feasible points and positive excess for
violations. Selection uses the original objective and breaks ties by trial ID.
Use `tell(id, value, constraints=(...), cost=...)` for external evaluation.

Forbidden complete assignments are filtered before issuance. `study.excluded`
counts distinct banned points. A measured violation consumes its slot and charge.
A missing or non-finite reading fails the trial. Report timeouts and OOM via
`status="timeout"` or `status="failed"`, with the known cost, or reconcile unknown
outcomes later. Failures have no violation score. With constraints, best_params
and best_value are both None when there is no feasible result. The journal binds
limits and scales, and caches the raw readings with the objective.

When upgrading from a development build that used the earlier constraint
encoding, settle pending attempts in the original environment. Start a new
run ID for constrained searches. Scalar runs keep their existing format.
Replay still checks the NumPy version, search settings and version labels.


## Discrete genetic search

Use `method="discrete_ga"` for a population of whole categories. Like local
search it uses `population_size` (default 10) proposals per round and supports
random, balanced or supplied starts. The best observed trial per configuration
enters an archive. The best population_size entries supply parents with linear
rank weights from N to 1. Earlier trial IDs win ties. This retains the elite
without an extra objective call. The original `ga` is unchanged. The
`rank_ga` control changes only its parent weights for minimization.

Uniform crossover selects a whole value from either parent per axis.
`crossover=False` copies the first parent. With probability `mutation`
(default 1) one mutable axis changes to a uniformly chosen different category.
After at most eight attempts per requested child on average, remaining slots
use the uniform fallback. The cumulative `study.rejected_children` counts internal draws rejected before
issuance. An accepted fallback uses a proposal slot, while rejected draws do
not. Inspect `source` and
`parents` on each trial. Set `unique=False` to charge repeated children.
The journal binds the operator options and records actual parent IDs.


## Hybrid search

Set `method="memetic", population_size=5, local_slots=2` to reserve the first
two positions for neighbors and the other three for genetic children. A partial
batch takes the local slots first. If neighbors run out, children fill the spare
slots. Unfilled genetic slots return to local search before the uniform fallback.
Both policies use one budget, the same archive and pending set. Local improvements
are eligible parents in the next batch. With no feasible points, the smallest
measured violations lead. Slots of 0 or the full population reproduce discrete
GA or local search, respectively, including the random streams.

Run `python -m examples.memetic` to see trial sources, parents, charges and
incumbent changes on a landscape with two basins. The final confirmation is
charged separately and does not change the search.
