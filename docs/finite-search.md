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
