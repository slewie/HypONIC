[![Documentation Status](https://readthedocs.org/projects/hyponic/badge/?version=latest)](https://hyponic.readthedocs.io/en/latest/?badge=latest)
# HypONIC -- Hyperparameter Optimization with Nature Inspired Computing

HypONIC minimizes functions over mixed search spaces and tunes scikit-learn
estimators using cross-validation. It runs on CPU with Python 3.10 or later.

## Installation

For the 0.2.0 candidate, run `python -m pip install .` from the source
checkout. Function search, finite grids and SQLite recovery need only NumPy
and NumExpr. Use `python -m pip install ".[sklearn,plot]"`
for model selection and history plots. Add the `parallel` extra for CPU
worker processes. Async objectives work with the base installation.

Once 0.2.0 is available on PyPI, install the same model selection extras
with `python -m pip install "hyponic[sklearn,plot]==0.2.0"`. The examples
and benchmark data require the corresponding checkout.
See the [migration notes](https://github.com/slewie/HypONIC/blob/main/CHANGELOG.md)
and [documentation](https://hyponic.readthedocs.io/en/latest/).

## Choose a configuration under a memory cap

Start in a fresh Python 3.10+ virtual environment at the root of the
checkout. Use the same revision for the package and the example.

```sh
python -m pip install .
python -I examples/memory_budget.py
```

This replays two recorded SmolLM2 measurement passes on CPU. The script
contains all 24 rows. It needs no model download, GPU or network after
installation. The first of 20 trials evaluates the original configuration.
On the reference run the search selected ID 9. A separate pass checked
it at 691 MiB against a 737 MiB cap. The original setting used 767 MiB.
The cap filters the final choice. Five of the 20 trials exceeded it,
reaching 809 MiB. A live search would need room for those trials too.

Try a higher cap, then pause and resume the original search. Use a fresh
journal filename for the pause demonstration.

```sh
python -I examples/memory_budget.py --memory 800 --requests 20000
python -I examples/memory_budget.py --journal run.sqlite --pause-after 7
python -I examples/memory_budget.py --journal run.sqlite
```

At 800 MiB both settings fit. The script estimates how many serial requests
recover the recorded search cost. The last command restores seven results
and evaluates the remaining 13. See the [walkthrough](https://github.com/slewie/HypONIC/blob/main/docs/finite-search.md#memory-budget-walkthrough)
for the units, cache behavior and limits of this estimate.

To compare skipping a search with keeping or replacing a setting after
payment, run `python -m examples.tuning_decision ledger --requests 5 20 21`.
The [decision walkthrough](https://github.com/slewie/HypONIC/blob/main/docs/tuning-decision.md)
shows how to price your own measurements and replay the memory and CPU
retrieval examples at different request volumes.

For an existing study or an Optuna export, run
`python -m examples.payback_inputs` with the sample records. The
[payback guide](https://github.com/slewie/HypONIC/blob/main/docs/payback.md)
shows how to supply costs, check eligibility and change the projected
volume without evaluating the objective again.

## Minimize a function

```python
import hyponic as hp

result = hp.minimize(
    lambda cfg: (cfg["x"] - 0.3) ** 2,
    space={"x": hp.Float(-1, 1)},
    method="iwpso",
    max_evals=60,
    seed=42,
)
print(result.best_params, result.best_value, result.n_evals)
```

The objective receives a dictionary. Use a tuple or `hp.Float(low, high)`
for a continuous interval. Use a list, a range or `hp.Choice(values)` for a
discrete dimension. Mixed choices keep their original types, including `None`.
Mixed-space methods include `"iwpso"` (default), `"pso"`, `"ga"` and `"random"`.

```python
import hyponic as hp

result = hp.minimize(
    lambda cfg: (cfg["x"] - 1) ** 2 + (cfg["y"] - 2) ** 2,
    space={"x": range(3), "y": range(3)},
    method="random",
    max_evals=20,
    seed=42,
)
assert result.n_evals == 9
assert result.best_params == {"x": 1, "y": 2}
```

Random search samples finite spaces without replacement and stops when the
last combination is evaluated. Use `replace=True` to allow repeats. A space
with any nonconstant continuous interval uses independent uniform draws.
For model search, pass `optimizer=hp.Random` to `HypONIC`.

## Search a finite grid

For a space of discrete choices, `"local"` changes one category at a time,
`"discrete_ga"` recombines whole categories, and `"memetic"` combines both moves.
These methods default to `unique=True`. The same flag enables duplicate repair
on the existing optimizers when every axis is discrete.

```python
import hyponic as hp

result = hp.minimize(
    lambda cfg: hp.Measurement(10 - cfg["depth"], cost=1,
                               constraints=(cfg["depth"] * 50,)),
    {"depth": range(1, 8)},
    method="local",
    population_size=3,
    max_evals=7,
    limits=(200,),
    seed=42,
)
assert result.best_params == {"depth": 4}
```

A measurement is feasible when each reading is at most its limit. If no
selection meets the limits, both best fields are `None`. See the
[finite search guide](https://github.com/slewie/HypONIC/blob/main/docs/finite-search.md)
and [paired comparisons](https://github.com/slewie/HypONIC/tree/main/benchmarks/discrete).

## External evaluation

```python
import hyponic as hp

study = hp.Study({"x": (-1, 1)}, seed=42, population_size=4, max_evals=11)
while not study.done:
    for trial in reversed(study.ask(4)):
        study.tell(trial.id, trial.params["x"] ** 2)
print(study.result)
```

One coordinator owns the study. `ask(n)` issues up to n trials from the current
generation, each with a zero-based ID, independent parameters and a reproducible
seed for the evaluator. An empty list means the generation is waiting for replies
or the study is done. Partial requests do not change generation boundaries.
The optimizer consumes results in ID order after the last reply.
`tell(id, status="failed")`, `"timeout"` and `"cancelled"` consume a trial slot.
Unknown IDs raise `KeyError`. Repeated replies return `False` and leave the
first result intact. Inspect `study.trials` for snapshots. A fully invalid
initial generation ends the original scalar methods with a `ValueError` on
result access. The categorical policies can restart from unused points and
return empty best fields if every trial fails.
The study snapshots the supplied space. Editing a choice or a returned
`study.space` copy has no effect on future proposals or the winner.

For a study, `max_evals` limits proposal slots. Once finished, `len(study.trials)`
counts those slots. `result.n_evals` counts evaluated trials, including failed
calls. `result.n_failures` counts the unsuccessful calls among them. Cache
hits and cancellations before dispatch count toward neither result counter.
For external work, a cancellation with no start time or charge defaults to
unstarted. Use `evaluated=True` for a cancelled call that ran, or
`evaluated=False` for a failure before dispatch. A zero charge alone does
not establish whether an evaluation ran.

## Parallel objectives

Install `.[parallel]` from a checkout for CPU workers. Pass a picklable
module-level function to `hp.minimize(objective, space, backend="process",
n_workers=4, timeout=30)`. Put the call inside an
`if __name__ == "__main__":` guard. The pool uses spawn, reuses workers and
replaces a worker if its call times out. Each worker has an independent
supervisor thread and a separate 60-second startup allowance. The supervisor
waits for the worker to initialize before sending data. The objective timeout
starts when the worker receives its input. Python serialization and OS process
creation can take time beyond these limits. Only the coordinator writes the
journal. Import numerical libraries at module scope so threadpoolctl can
limit loaded BLAS and OpenMP pools. NumExpr uses one thread per process.
Set estimator and inner CV `n_jobs=1` to avoid nested parallelism.

For cooperative I/O use `await hp.minimize_async(objective, space,
n_workers=8, timeout=5)` with an async objective that allows cancellation.
The same backends are available via `study.run` and `await study.run_async`.
Both limit in-flight calls, record failures and timeouts per trial, and wait
for the generation before updating the optimizer. Serial calls propagate
exceptions. Set `pass_trial=True` to receive the trial including its ID and
seed instead of just the parameter dictionary. Timeouts are in seconds.
An expired local timeout cannot establish whether a remote service billed a call.

## Durable studies

```python
import tempfile
from pathlib import Path
import hyponic as hp

versions = {"data": "sample-1", "model": "tree-2", "evaluator": "loss-1"}
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "study.db"
    with hp.Journal(path, versions=versions, max_cost=20, cost_bound=2) as log:
        study = hp.Study({"x": (-1, 1)}, seed=42, max_evals=10, journal=log)
        result = study.run(lambda p: hp.Measurement(p["x"] ** 2, cost=1))
        assert log.budget.confirmed == 10
    with hp.Journal(path, versions=versions, max_cost=20, cost_bound=2) as log:
        restored = hp.Study({"x": (-1, 1)}, seed=42, max_evals=10, journal=log)
        assert restored.result == result
```

Use a persistent local path for recovery. One coordinator holds the SQLite
file exclusively. A trial and its reservation are committed before dispatch.
Reopen a new journal with the same run ID, options, dimension order and versions.
The study reconstructs optimizer state from its seed and ordered scores, checks
generated points against the journal and never replays objective calls.
Keep the same optimizer code and NumPy version. A stop due to cost records
the final generation boundary. Later additions to the shared cache cannot
change a completed result. A failed reservation rolls back the entire ask
batch, including any cache hits in that batch. Parameters are recorded in
plain text and must be finite scalar values or nested lists, tuples and dicts.
Keep secrets out of parameters and errors.

An interrupted request has an unknown outcome. Use the pair `(run_id, trial.id)`
as the executor's idempotency key. Inspect `study.unresolved` and call
`study.reconcile(lookup)` with a function that returns the recorded measurement
for a trial or `None` if still unknown. No new work is issued until reconciliation.
If the executor confirms cancellation, call
`study.tell(trial.id, status="cancelled", cost=0)`. The journal cannot guarantee
exactly-once execution at a remote provider.

Use integer units for charges. A journal tracks confirmed costs even without
a limit. Return `Measurement` or supply `cost=` to `tell` for paid evaluations.
A successful scalar result without a charge means zero cost and is accepted
only when both `max_cost` and `cost_bound` are unset. With a journal, an
exception, timeout or cancellation without a confirmed charge leaves the
outcome unknown in all execution modes. Resolve a confirmed free failure
with `study.tell(trial.id, status="failed", cost=0)`.

A hard limit requires a reliable per-call upper bound.
Unknown charges retain their reservations. If an actual charge exceeds the
bound it is recorded and new paid work stops. With only `max_cost`,
`log.budget.soft` is true and in-flight requests can overshoot the limit.

Set `deterministic=True` only for objectives fully determined by parameters
and the version context, independent of trial seed. Include any prompt and
other inputs in `versions`. Use a new `run_id` for changed settings. Cache
hits consume a proposal slot but no evaluation or charge. To measure a new
proposal explicitly even on a cache hit, use `ask(n, repeat=True)`. With
`unique=True`, this remeasures the last issued configuration while the study
is active. For repeated random draws set `replace=True` and `unique=False`.

## Reproducible runs

All built-in numeric solvers accept a local random seed and a limit on objective calls.
The finite search policies accept both options through `Study` and `minimize`.

```python
from hyponic import IWPSO

solver = IWPSO(seed=42, population_size=10, epoch=5, max_evals=37)
point, score = solver.solve({
    "fit_func": lambda x: x @ x,
    "lb": [-2.0, -2.0], "ub": [2.0, 2.0], "minmax": "min",
})
print(point, score, solver.n_evals)
```

### Run controls

Each solve resets the counters, records and generator. Seed any stochastic objective
separately. The initial population counts toward `max_evals`. A small budget
truncates the initial or final batch. The epoch limit and early stopping can
end the search sooner. An initialization-only run has no epoch entries.

Low-level `solve` and model search evaluate objectives sequentially.
The built-in numeric solvers accept `mode="multithread"` and positive
`n_workers` for compatibility. They draw initial points in a single array
and create no worker threads.

### Objective and results

Bounds and interval widths must be finite in float64. Each objective call
receives its own copy of the point. You can retain it in a log or modify it
without changing the optimizer's coordinates. Return a real scalar. Python
and NumPy integer scores retain their exact ordering even beyond `2**53`.
Large integers may switch score arrays to object dtype.

`n_attempts` counts evaluation requests, `n_evals` counts actual calls including
failures, and `n_failures` counts exceptions and non-finite scores. Exceptions
propagate. Non-finite scores cannot win, and a fully invalid initial batch
raises `ValueError`. If initialization fails, the optimizer's best score and
solution getters return `None`. Reading results never calls the objective.

Save `history = solver.history` after a successful run. Its best-point getters
keep that run's results when you reuse the solver, even with no completed epochs.
If the current population has no finite score, the global record survives. Both current
best getters return `None`, `history.get_current_best()` returns `(None, None)`,
and the current point and score arrays contain `NaN` for that epoch.
History contains only completed epochs, including after an objective raises.
A failed parameter check on a new search clears the optimizer's previous
results. Save the previous history before starting a new search.
`early_stopping` counts consecutive
epochs without improvement. Use `population_size` for the batch size. The
legacy `pop_size` alias emits a deprecation warning. Unknown options raise an error.

PSO and IWPSO keep a separate record for each particle. The current best
describes the last evaluated batch, including a partial final batch. The global
best covers the full run. Ties retain the original personal and global records.

GA supports both directions and single-parameter searches. Finite parents
with equal scores are equally likely to be selected. If a generation loses
the best candidate, GA restores it to the parent pool without evaluating it
again. The recorded generation score still describes the offspring evaluated
in that step.

## Model selection

Install the model search dependencies from a source checkout with
`python -m pip install ".[sklearn]"`. This example uses a calibrated SVC
because log loss requires class probabilities. The outer test set is used
only after the search.

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_wine
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from hyponic import HypONIC

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)
model = CalibratedClassifierCV(SVC(), cv=3)
search = HypONIC(
    model, X_train, y_train, metric="log_loss", cv=3, refit=True, seed=42, max_evals=6
)
params, loss = search.optimize({"estimator__C": (0.01, 10.0)})
assert search.n_fits_ == 6 * 3 + 1
print(params, loss, search.n_fits_)
print(log_loss(y_test, search.get_optimized_model().predict_proba(X_test)))
```

### Changes from 0.1.1

`HypONIC(model, X, y, metric, optimizer, ...).optimize(space)` still returns
`(params, score)`. The score is now the mean on validation folds instead of the
training score. The default `cv=5` uses stratified folds for classification.
You can also pass a splitter or an iterable of disjoint train/validation index
pairs. All candidates use the same splits. A one-shot iterator is stored for
reuse. A splitter's `split` method runs once per search. Include preprocessing
in a Pipeline and use estimators that support `sklearn.base.clone`.

Precomputed kernel and distance matrices must be square. Each validation
fold uses only the training columns. Automatic KNN ranges cap the number of
neighbors at the size of the smallest training fold. Explicit ranges are
used as supplied.

- Choose `metric=` for a HypONIC name or a function of targets and predictions.
  Losses are minimized. RMSLE compares log1p-transformed values. Built-in cross-entropy metrics use `predict_proba`
  and the fitted class order. Use `metric="accuracy"` for label-only classifiers.
  Set `problem_type="regression"` or `"classification"` for ambiguous targets.
- Use `scoring=` for an sklearn scorer name or a callable taking the estimator,
  validation features and targets. Scores are maximized, including negative
  losses such as `neg_log_loss`. Pass only one of `metric` and `scoring`.
- `cv_results_` contains parameters, individual fold scores, means and standard
  deviations in evaluation order. `n_fits_` counts top-level estimator fits.
  The example performs 18 fold fits and one final fit. Internal calibration
  fits are excluded.
- Each fit uses a fresh clone. By default the first call to
  `get_optimized_model()` fits the winner on all supplied training rows.
  Set `refit=True` to do that during `optimize`. Both paths cache the result
  in `best_estimator_` and leave the original estimator unchanged.
  Returned parameter dictionaries are independent snapshots. Editing one
  does not alter a future refit. Mutable choices are copied for each evaluation.

### Binary labels

Precision, recall, F1 and F-beta use `pos_label=1` by default. Any other
class in a binary problem is negative. Use an explicit positive label for
strings. Undefined ratios return zero. For multiclass scoring choose an
averaging rule such as `scoring="f1_macro"`.

```python
import hyponic as hp
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import make_scorer

X = np.arange(12)[:, None]
y = np.tile(["cat", "dog"], 6)
dog_f1 = make_scorer(hp.f1_score, pos_label="dog")
search = hp.HypONIC(
    DummyClassifier(strategy="constant"), X, y, scoring=dog_f1,
    optimizer=hp.Random, cv=3, seed=7, max_evals=2,
)
params, score = search.optimize({"constant": ["dog", "cat"]})
assert params == {"constant": "dog"}
assert np.isclose(score, 2 / 3)
```

Pass `pos_label` to `make_scorer` or directly to `hp.f1_score`.
A `functools.partial` wrapper around F1 loses its direction attribute.
Passing that wrapper as `metric` makes HypONIC minimize it after a warning.
For probability losses, `labels` describes the column order. Model search
gets this order from the fitted estimator's `classes_`.

`hp.confusion_matrix` is a diagnostic function. It keeps the HypONIC layout
`[[TP, FP], [FN, TN]]` and returns a matrix. Search objectives require a scalar.

### Custom metrics

Use `@hp.minimize_metric` or `@hp.maximize_metric` to register a scalar
metric and set its direction. Pass the function or its alias as `metric`.

```python
import hyponic as hp
import numpy as np

@hp.minimize_metric
@hp.add_metric_aliases("median_error")
def median_absolute_error(y_true, y_pred):
    return np.median(np.abs(np.asarray(y_true) - y_pred))

assert median_absolute_error([1, 4], [2, 5]) == 1
```

## Experimental optimizers

SA, ABC, ACO, CS and GWO support direct `solve` and model selection with
`HypONIC`. Pass the class as `optimizer=hp.GWO` for model selection. These
five methods are experimental and unavailable in `Study` and `minimize`.

```python
import hyponic as hp

solver = hp.GWO(population_size=8, epoch=10, max_evals=37, seed=7)
point, score = solver.solve({
    "lb": [-5, -5], "ub": [5, 5], "minmax": "min",
    "fit_func": lambda x: (x[0] - 1)**2 + (x[1] + 2)**2,
})
assert solver.n_evals == 37
print(point, score)
```

The global best includes initialization and all later evaluations. The
current best describes the surviving population. A budget can interrupt an
epoch partway through a group of scouts or replacement nests. Compare
solvers by actual calls when each evaluation has the same cost.

See the [algorithm variants and limitations](https://github.com/slewie/HypONIC/blob/main/docs/experimental-optimizers.md)
and the [comparison protocol](https://github.com/slewie/HypONIC/tree/main/benchmarks/legacy).
The [paired results against Random](https://github.com/slewie/HypONIC/blob/main/benchmarks/legacy/repeat/analysis.md)
cover four synthetic functions with 48 fresh starts per function.

## Examples and checks

With `.[parallel]` installed, run `python -m examples.parallel_search` to
compare two CPU workers with two simulated async requests in flight. The
example reopens a temporary journal and checks every recorded trial. Use a
persistent path to retain the journal after the program exits.

From the repository root, run `python -m examples.source_replay` to select
three of seven sources on a synthetic log and compare the training and
held-out coverage of greedy, random and exhaustive search.
Each row represents one question. A zero is an observed miss. Missing
observations are rejected because their outcomes are unknown.

The [benchmark report](https://github.com/slewie/HypONIC/blob/main/benchmarks/results.md)
compares Random, IWPSO and Optuna TPE under fixed call budgets. See the
[protocol](https://github.com/slewie/HypONIC/tree/main/benchmarks) for the splits,
versions and reproduction command.

### Offline model routing

From the repository root, run `python -m pip install ".[sklearn]"` and then
`python -m examples.routerbench`. The example tunes a two-model router
on synthetic data and scores it on held-out questions. It uses no API keys.

In the separate [RouterBench replay](https://github.com/slewie/HypONIC/tree/main/benchmarks/routerbench),
a simple length rule cut estimated historical cost by 11.08% while accuracy
fell by 0.90 percentage points. The uncertainty interval crossed the allowed
one-point drop. See the [full results](https://github.com/slewie/HypONIC/blob/main/benchmarks/routerbench/results.md)
for the comparison with IWPSO, Random, Optuna TPE and exhaustive search.

### Local inference tuning

Run `python -m examples.llama_bench` from the repository root to read a synthetic
throughput sample with the standard library. The separate
[llama.cpp experiment](https://github.com/slewie/HypONIC/tree/main/benchmarks/llama_cpp)
compares Random, Optuna TPE, GA, PSO and IWPSO on measured latency tables.
It includes fresh checks on the GPU and a separate two-client server workload
with limits on time to first content and memory.

### GPU experiments

From the repository checkout, the [GPU experiments](https://github.com/slewie/HypONIC/tree/main/benchmarks/gpu)
compare Triton matrix product tuning with Random, IWPSO and Optuna TPE.
A separate batch prototype measures the complete IWPSO search in NumPy
and PyTorch. The GPU dependencies are optional and the prototype lives
outside the installed library.

### Running tests

Install the test dependencies in a fresh virtual environment. From the
repository root, use the short selection during development.

```bash
python -m pip install ".[test]"
python -m pytest -q -m "not slow and not release and not gpu"
```

Run `python -m pytest -q` for the full suite. CI runs the full suite on
pull requests and pushes to `main`.

| Selection | Scope |
| --- | --- |
| `-m unit` | Algorithms, metrics and data structures |
| `-m integration` | Model selection, execution, persistence, examples and benchmarks |
| `-m release` | README examples, plotting and distribution checks |
| `-m slow` | Timing, process startup, repeated I/O, package builds and expensive fits |

Each test under `tests/` needs exactly one scope (`unit`, `integration` or
`release`). Pytest checks each collected case, including inherited and
parameter-specific markers, before applying `-m` and `-k` filters.
Add `slow` for expensive cases and `gpu` for tests that require GPU hardware.
Use `--durations=10` to identify the slowest steps.

### Coverage

The Ubuntu job reports statement and branch coverage of `hyponic` alongside
the Python and coverage.py versions. Branch counts can change across versions.
To reproduce the CI report, use the test environment above with Python 3.11
and run these commands from the repository root.

Start each independent measurement with `coverage erase`. This removes the
previous report data and any uncombined worker files left by an interrupted
run. To keep earlier results, first set `COVERAGE_FILE` to a file in a new,
empty directory and keep it set for all coverage commands. The combine step
includes results from multiprocessing workers.

```bash
python -m pip install "coverage==7.18.0"
python -m coverage erase
python -m coverage run -m pytest -q
python -m coverage combine
python -m coverage report
```
