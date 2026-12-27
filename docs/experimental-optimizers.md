# Experimental population optimizers

Use these classes with the [numeric example](../README.md#experimental-optimizers)
or pass one as the `optimizer` class to `HypONIC`. Each supports minimization
and maximization. Each clips proposals to the box. They have no ask/tell,
journal or parallel evaluation interface.

## Comparing runs

Set `seed` on the solver. It creates a fresh local NumPy generator for each
solve. Seed the objective separately. Older code that called `np.random.seed`
must now pass an explicit solver seed for repeatability. Expect different
trajectories from earlier versions.

With a population of size N, initialization costs N calls unless the remaining
budget is smaller. A full epoch costs the following number of additional calls.

| Solver | Calls per epoch | Practical limitation |
| --- | --- | --- |
| SA | N | Rescaling scores changes the chance of accepting a worse point. |
| ABC | 2N plus up to N scouts | Individual coordinates can improve slowly on coupled variables. |
| ACO | N | Computing coordinate spreads scans the archive once per proposal. |
| GWO | N | Shifting the search box and optimum can change the trajectory. |
| CS | 1 plus 0 to N replacements | The number of calls varies from epoch to epoch. |

Set `max_evals` for the overall call limit. A repeated point still costs a call.
For model search, one call can require multiple fold fits. Inspect `n_fits_`
on the search object. The first limit reached ends the run, including `epoch`
and `early_stopping`. Only the evaluated part of the last step can update the
population. The global record keeps the first best finite evaluation even if
that individual leaves the population.

## Implementation choices

### SA

Each member follows a separate [simulated annealing](https://enluzhou.gatech.edu/papers/SMCSA_Aug05.pdf#page=4)
trajectory. The shared temperature decreases linearly from 1 with a floor
of 0.01 across the reachable epochs. A one-epoch run uses 1. Each coordinate
moves uniformly by up to 10% of its interval times the temperature. Finite
improvements and ties are accepted. A worse score with absolute gap g is
accepted with probability exp(−g/T).

### ABC

This [artificial bee colony](https://www.scholarpedia.org/article/Artificial_bee_colony_algorithm)
variant visits each source once, then samples onlookers with replacement.
Selection uses positive ranks of distinct finite scores. Equal scores have
the same rank, and the best rank has the largest weight. Each visit changes
one free coordinate by a uniform multiple in [−1, 1] of its difference from
another source. A singleton or zero difference triggers a uniform draw on
that axis. Only strict improvements reset the failed-visit counter. Scouts
replace sources with at least `limits` consecutive failures after both phases.

### ACO

HypONIC uses a custom continuous variant inspired by
[continuous ant colony optimization](https://www.sciencedirect.com/science/article/pii/S0377221706006333).
It retains the best N points from parents and proposals together. Each
coordinate draws a donor with weights proportional to
`pheromone**alpha * rank**beta`. The rank convention matches ABC. If all
eligible trails vanish, selection uses rank alone. Gaussian proposals center
on the selected coordinate with half the mean absolute distance to the
archive along that axis as standard deviation. A collapsed axis uses 10%
of its interval. Surviving coordinates inherit their donors' trails. Initially
trails are one. At initialization and after selection, `rho` blends each
trail toward `q` times its rank divided by the best rank.

When upgrading, revisit `beta`. The earlier sampler used this exponent on
inverse distance to a random coordinate. The new sampler uses it on rank.
Setting `beta=0` removes the direct rank factor. Ranks can still affect
pheromone updates. Setting both `alpha` and `beta` to zero makes donor
selection uniform among eligible entries.

### GWO

The [grey wolf](https://www.sciencedirect.com/science/article/pii/S0965997813001853)
update uses a snapshot of the three best finite members, or fewer if needed.
With no finite members it uses the global best. Each wolf averages the
pulls `leader − A * abs(C * leader − wolf)`. A and C are independent for
each coordinate, wolf and leader. C is uniform on [0, 2]. A is uniform on
[−a, a]. For T reachable epochs, the zero-based epoch t uses
`a = 2 * (1 − t/T)`. The first step uses 2 and the last uses 2/T,
including a partial step. This avoids forcing a full last batch to the
same leader mean. Clipping or population collapse can still cause repeats.
Since the formula multiplies the leader by C before subtracting the wolf,
shifting every coordinate by a constant can change the search path.

### CS

Each [cuckoo search](https://arxiv.org/abs/1003.1594) step draws a source
nest and a target independently. The [Mantegna flight](https://pmc.ncbi.nlm.nih.gov/articles/PMC4132487/)
uses exponent 1.5, scaled by `alpha * k` and the displacement from the
global best. A source at the record uses 10% of the interval widths instead.
Only a strict improvement replaces the target. Then a binomial draw with
N trials and probability `pa` determines how many of the worst nests to
replace uniformly. A partial replacement phase starts with the worst nest.

## Support decision

All five remain experimental. In the [repeat study](../benchmarks/legacy/repeat/analysis.md),
ACO and GWO beat Random more often than they lost on each function after
adjusting for multiple comparisons. ABC also met the threshold on Rastrigin.
The [protocol](../benchmarks/legacy/README.md) covers four five-dimensional
functions with a primary budget of 121 calls. Model selection can behave
differently, especially with discrete choices, noise or expensive evaluations.
