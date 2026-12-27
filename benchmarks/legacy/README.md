# Fixed-budget checks for experimental optimizers

[Paired comparisons and sensitivity checks](repeat/analysis.md) ·
[Fresh-start chart and quartiles](repeat/results.md) ·
[Run records](repeat/runs.jsonl) · [Environment](repeat/environment.json)

With 121 calls on 48 new starts per objective, ACO won 188 of 192 pairs
against Random and GWO won 185. Both won more often than Random on each
of the four functions after adjusting for multiple comparisons. ABC also
showed an advantage on Rastrigin. The other comparisons did not reach
the adjusted threshold. The same seeds recur across functions, so the
totals describe outcomes and do not rank ACO against GWO.

The revised GWO schedule avoids spending an entire final batch on the
leader mean. On the original 24 starts GWO won 95 pairs against Random,
up from 94. Compared directly with its earlier version, GWO improved 52
times, tied twice and lost 42 times. The median gap improved on Rosenbrock
and negative L1 and worsened on Quadratic and Rastrigin. Moving both the
box and target by 10 reduced GWO wins against Random from 91 to 81 under
separate random streams. Its update depends on the coordinate origin.

## Design

Each method receives the same 12 initial points for a given seed. We use
default algorithm parameters and set both `epoch` and `max_evals` to the
call budget with early stopping disabled. Initialization, repeated points,
scouts and replacements all consume calls. Different algorithms complete
different numbers of epochs. Random samples uniformly with replacement.

| Panel | Seeds | Calls | Random streams after the start |
| --- | --- | ---: | --- |
| archive | 100–123 | 121 | Original solvers, shared seed |
| matched | 100–123 | 121 | Revised solvers, shared seed |
| split | 100–123 | 121 | Separate |
| short | 100–123 | 120 | Separate |
| long | 100–123 | 132 | Separate |
| translated | 100–123 | 121 | Separate, all coordinates shifted by +10 |
| fresh | 20000–20047 | 121 | Separate, primary comparisons |

The [archive](results.md) retains the [original records](runs.jsonl) and
[environment](environment.json). In the archive and matched panels each
solver continues from the same generator state after initialization.
Some random draws therefore coincide across solvers. For separate streams,
the benchmark resets each generator immediately after call 12 using
`SeedSequence([seed, method_index, 793])` with indices 0 through 5 in
the order Random, SA, ABC, ACO, GWO and CS. This only affects the benchmark.
The six new panels contain 4,032 runs and 493,632 calls.

For each point in the box [−5, 5]⁵ let `d = x − (−2, 1, 0.5, 3, −1.5)`.
All optima have score zero.

| Function | Objective |
| --- | --- |
| Quadratic | Minimize the sum of squared offsets weighted by 1, 10, 100, 1000 and 10000. |
| Rosenbrock | Set z = d + 1 and minimize the sum of 100(zᵢ₊₁ − zᵢ²)² + dᵢ² over the four adjacent pairs. |
| Rastrigin | Minimize the sum of dᵢ² + 20 sin²(πdᵢ). |
| Negative L1 | Maximize the negative sum of absolute offsets. |

The gap is the absolute value of the best observed score. Each pair compares
unrounded gaps for the same function and seed, with exact equality scored as
a tie. Quartiles use linear interpolation. Results cover a narrow range of
call budgets on deterministic CPU objectives. They do not measure throughput, noisy
objectives, model selection or an advantage over other optimization libraries.

## Inference

Only the fresh panel is used for inference. Each method and objective
gives 48 pairs. The effect size is the median of the per-seed ratios
of final gap to Random gap. A ratio below one favors the solver.
For the [two-sided exact sign test](https://itl.nist.gov/div898/software/dataplot/refman1/auxillar/signtest.htm)
the null gives equal win and loss probabilities conditional on a non-tie.
Ties remain in descriptive counts and are excluded from the test.
[Holm adjustment](https://stat.ethz.ch/R-manual/R-devel/RHOME/library/stats/html/p.adjust.html)
controls the family-wise error rate at 0.05 across all 20 tests. Seeds
vary within each objective. The four functions were fixed throughout.

## Reproduce

Run from the repository root with the core dependencies installed.

```sh
python -m benchmarks.legacy.repeat --out build/legacy
python -m benchmarks.legacy.repeat --source benchmarks/legacy/repeat/runs.jsonl --out build/replay
python -m benchmarks.legacy.compare --source benchmarks/legacy/runs.jsonl --out build/archive
```

The first command checks every point, the shared start, the full Random
trajectory, the exact call count and the returned pair against the first
best observation. It saves one record per run with the winning point,
signed score, initial gap and counts. The second and third commands rebuild
the updated and original reports. Replay reconstructs the Random baseline
from each seed and recalculates all scores from coordinates before counting
ties. It allows minor numeric differences in the recorded scores across
environments. Validating every adaptive proposal requires a full run.
