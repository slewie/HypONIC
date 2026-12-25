[![Documentation Status](https://readthedocs.org/projects/hyponic/badge/?version=latest)](https://hyponic.readthedocs.io/en/latest/?badge=latest)
# HypONIC -- Hyperparameter Optimization with Nature Inspired Computing

*HypONIC* is a hyperparameter optimization library that uses various nature inspired computing algorithms to optimize
the hyperparameters of machine learning models. The library provides a simple interface for Sklearn, XGBoost, LightGBM models.

*Documentation*: https://hyponic.readthedocs.io/en/latest/

## Known limitations in 0.1.1

- HypONIC ranks models on their training data. Evaluate the selected model on
  held-out data before drawing conclusions about generalization.
- The built-in classification losses receive predicted labels. Binary cross-entropy
  can return NaN, and multiclass log loss can favor incorrect predictions.
- PSO and IWPSO can lose personal bests. GA can miss the best observed score
  during maximization and fails on single-parameter searches.
- Check that objective values are finite. The optimizers can propagate NaN or
  infinity into their results.

## Reproducible runs on the development branch

PSO, IWPSO and GA accept a local random seed and a limit on objective calls.
Other optimizers reject these options. For example, from a source checkout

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

These three optimizers draw the population in one vectorized operation and
call the objective sequentially. They accept `mode="single"`, `mode="multithread"`
and positive `n_workers` for compatibility. Neither setting starts worker threads.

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
If a later batch has no finite score, the global record survives. Both current
best getters return `None`, `history.get_current_best()` returns `(None, None)`,
and the current point and score arrays contain `NaN` for that epoch.
After early stopping, raw arrays can contain unused trailing zeros. Use
`history.get_global_best()` for the final result.

PSO and IWPSO keep a separate record for each particle. The current best
describes the last evaluated batch, including a partial final batch. The global
best covers the full run. Ties retain the original personal and global records.

GA supports both directions and single-parameter searches. Finite parents
with equal scores are equally likely to be selected. If a generation loses
the best candidate, GA restores it to the parent pool without evaluating it
again. The recorded generation score still describes the offspring evaluated
in that step.

## Running the tests

From the repository root in a fresh virtual environment, run

```bash
python -m pip install ".[sklearn]" pytest
python -m pytest -q
```

The CPU suite runs on Linux and Windows. Use `python -m pytest -q -rx` to see
known failures and their task IDs. Each expected failure is strict, so a fix
will fail CI until its marker is removed. Use `--runxfail` to reproduce the
underlying failures. The timing scripts in `experiments/` run separately.

## Library Structure
```
|-- hyponic/
|   |-- hyponic.py
|   |-- space.py
|   |
|   |-- metrics/
|   |   |-- classification.py
|   |   |-- regression.py
|   |   |-- decorators.py
|   |
|   |-- optimizers/
|   |   |-- base_optimizer.py
|   |   |
|   |   |-- swarm_based/
|   |   |   |-- ABC.py
|   |   |   |-- ACO.py
|   |   |   |-- PSO.py
|   |   |
|   |   |-- physics_based/
|   |   |   |-- SA.py
|   |   |
|   |   |-- genetic_based/
|   |       |-- GA.py
|   |
|   |-- space/
|   |   |-- encoders.py (planned)
|   |   |-- mappers.py  (planned)
|   |
|   |-- utils/
|       |-- history.py
|       |-- problem_identifier.py
|
|   |--confi/
|   |   |-- sklearn_models.py
|-- examples/
    |-- datasets/
```
## Installation
### Install from PyPI
```bash
pip install hyponic
```
## Minimal Example
This is a minimal example for tuning hyperparameters of the `SVC` from `sklearn`.
The default optimization is *Inertia Weight Particle Swarm Optimization* (IWPSO),
as it has high applicability and has shown fast convergence.

```python
# 1. Import of the model, dataset, metric and optimizer
#    with the algorithm of choice
from sklearn.svm import SVC
from sklearn.datasets import load_wine

from hyponic.hyponic import HypONIC

#    ...in this case, log_loss and Inertia Weight PSO
from hyponic.metrics.classification import log_loss
from hyponic.optimizers.swarm_based.PSO import IWPSO

# 2. Creating the model and loading the dataset
model = SVC()
X, y = load_wine(return_X_y=True)

# 3. Defining our problem
hyperparams = {
    "C": (0.01, 1),
    "kernel": ["linear", "poly", "rbf", "sigmoid"],
    "degree": [2, 3, 4, 5],
}

# 4. Parameterizing the optimizer
optimizer_kwargs = {
    "epoch": 10,
    "population_size": 10,
}

# 5. Passing all to the optimizer
hyponic = HypONIC(
    model,
    X, y,
    log_loss,
    optimizer=IWPSO,
    **optimizer_kwargs
)

# 6. Solving for the given problem
hyponic.optimize(hyperparams, verbose=True)
print(hyponic.get_optimized_parameters())
print(hyponic.get_optimized_metric())
print(hyponic.get_optimized_model())
```

## Features
*HypONIC* supports different nature inspired computing algorithms.
Please note that the library is currently under development and may contain a significant number of bugs and errors.
All algorithms are subject to further improvement.

The following algorithms are currently implemented or are planned to be implemented:

**Swarm-based:**
- - [x] Particle Swarm Optimization (PSO)
- - [x] Inertia Weight PSO (IWPSO)
- - [x] Ant Colony Optimization (ACO)
- - [x] Artificial Bee Colony (ABC)
- - [x] Grey Wolf Optimizer (GWO)
- - [x] Cuckoo Search (CS)
- - [ ] Firefly Algorithm (FA)

**Physics-based:**
- - [x] Simulated Annealing (SA)

**Genetic-based:**
- - [x] Genetic Algorithm (GA)


The following features are currently implemented or are planned to be implemented:
- - [x] Early stopping based on the number of epoch without improvement
- - [x] History of optimization
- - [x] Parallelization
- - [x] Visualization of the history
- - [ ] Visualization of the optimization process
- - [ ] Customizable stopping criteria
- - [ ] Partial fit
- - [ ] Different population initializations
- - [x] Identifying the problem type (regression, classification)
- - [ ] Support for pytorch or keras models
- - [x] Default hyperparameter space for several models

## Implementation details
*HypONIC* library follows a common high-level approach by providing a unified interface for applying an optimization algorithm
of choice to the parameters of a machine learning model (based on the `BaseEstimator` from the `sklearn`). Evaluation of the
optimization process is done by a metric of choice.

### Metrics
*HypONIC* provides a list of classical evaluation metrics:

- Mean Squared Error
- Mean Absolute Error
- Root Mean Square Error
- Huber Loss
- Log Loss
- Binary Cross entropy
- Precision Score
- Accuracy Score
- Recall Score
- F1 Score
- R2 Score
- ...and many others.

*HypONIC* library provides decorators for annotating custom metrics:
`@minimize_metric`, `@maximize_metric`, and `@add_metric_aliases`.

Use case for the first two decorators is to annotate the metric function with the optimization goal, i.e. let's say
we want to add a custom metric function `custom_metric` to the library, and we want to minimize it. To do so, we
annotate the function with the `@minimize_metric` decorator:

```python
from hyponic.hyponic import HypONIC
from hyponic.optimizers.swarm_based.PSO import IWPSO
from hyponic.metrics.decorators import minimize_metric

model = ...
X, y = ..., ...
optimizer_kwargs = ...

# -- HERE IS THE DECORATOR --
@minimize_metric
def custom_metric(y_true, y_pred):
    ...

hyponic = HypONIC(model, X, y, custom_metric, optimizer=IWPSO, **optimizer_kwargs)
```

Under the hood, the decorator adds a `minimize` attribute to the function, which is later used by the optimizer to
determine the optimization goal.

Not only that, but the decorator also adds the function to the list of available metrics, so that it can be used
as a string literal in the `HypONIC` constructor, i.e.

```python
from hyponic.hyponic import HypONIC
from hyponic.optimizers.swarm_based.PSO import IWPSO
from hyponic.metrics.decorators import minimize_metric

model = ...
X, y = ..., ...
optimizer_kwargs = ...

@minimize_metric
def custom_metric(y_true, y_pred):
    ...

hyponic = HypONIC(model, X, y, "custom_metric", optimizer=IWPSO, **optimizer_kwargs)
```

For the standard metrics, the decorators are already applied, so that they can be used as string literals in the
`HypONIC` constructor without the need to import them from the `hyponic.metrics` module.

By default, function aliases are generated from the function name, however, it is possible to add custom aliases
using the `@add_metric_aliases` decorator:

```python
from hyponic.hyponic import HypONIC
from hyponic.optimizers.swarm_based.PSO import IWPSO
from hyponic.metrics.decorators import minimize_metric, add_metric_aliases

model = ...
X, y = ..., ...
optimizer_kwargs = ...

hyperparams = ...

@minimize_metric
@add_metric_aliases("custom_metric", "short_alias")
def custom_metric(y_true, y_pred):
    ...

hyponic = HypONIC(model, X, y, "short_alias", optimizer=IWPSO, **optimizer_kwargs)
hyponic.optimize(hyperparams, verbose=True)
```

Output that this code produces will show that the `short_alias`, used as a metric alias, resolves to the `custom_metric`.


### Hyperparameter Space
*HypONIC* library supports mixed space of hyperparameters, meaning that one optimization space can have both
dimensions of discrete and continuous parameters. The notation for each space is the following:

```python
hyperparams = {
    "min_impurity_decrease": (0.0, 0.9),              # Continuous space -- (lower bound, upper bound)
    "min_samples_split": [2, 3, 4, 5, 6],             # Discrete space   -- a list of values of any type
    "criterion": ["absolute_error", "squared_error"]  # Discrete space   -- a list of values of any type
}
```

For the discrete space an automatic uniform mapping* to the continuous space is provided if needed. Discrete space of
non-numerical values is encoded first and then uniformly mapped to the continuous space.

*is subject to change
