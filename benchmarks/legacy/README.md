# Fixed-budget checks for experimental optimizers

With 121 calls in five dimensions, ACO and GWO had the smallest median
gaps on each of the four functions. GWO won 94 of 96 pairs against Random.
ACO won 93, tied one and lost two. These counts reuse the same 24 starting
populations across functions. A one-win difference cannot establish which
solver works better in general.

SA lost 16 of 24 pairs on both Rosenbrock and negative L1. ABC tied Random
in win count on Rosenbrock despite its lower median gap. CS won 13 of 24
pairs on negative L1. The [tables and chart](results.md) include all runs,
quartiles and the number of distinct points evaluated.

## Design

Each solver starts from the same 12 uniform points for each seed from 100
through 123. We use default algorithm parameters and set both `epoch` and
`max_evals` to 121 with early stopping disabled. Initialization, repeats,
scouts and replacements all consume calls. Different algorithms complete
different numbers of epochs. The baseline uses independent continuous draws
after initialization. The seed pairs starts, without synchronizing later draws.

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
a tie. Quartiles use linear interpolation. Results describe one CPU call budget
on deterministic synthetic functions. They do not measure throughput, noisy
objectives, model selection or an advantage over other optimization libraries.

## Reproduce

Run from the repository root with the core dependencies installed.

```sh
python -m benchmarks.legacy.compare --out build/legacy
python -m benchmarks.legacy.compare --source benchmarks/legacy/runs.jsonl --out build/replay
```

The first command checks every point, the shared start, the exact call count
and the returned pair against the first best observation. It saves the
[environment](environment.json) and one [record per run](runs.jsonl) with the
winning point, signed score, initial gap and counts. The second command checks
the records and regenerates the report without running any solvers. Verifying
every call requires the first command. Small numeric differences are possible
across environments.
