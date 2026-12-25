[![Documentation Status](https://readthedocs.org/projects/hyponic/badge/?version=latest)](https://hyponic.readthedocs.io/en/latest/?badge=latest)
# HypONIC -- Hyperparameter Optimization with Nature Inspired Computing

*HypONIC* is a hyperparameter optimization library that uses various nature inspired computing algorithms to optimize
the hyperparameters of machine learning models. The library provides a simple interface for Sklearn, XGBoost, LightGBM models.

*Documentation*: https://hyponic.readthedocs.io/en/latest/

## Minimize a function

From a source checkout, install the library with `python -m pip install .`.
The examples below use the development API.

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
Supported methods are `"iwpso"` (default), `"pso"`, `"ga"` and `"random"`.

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

## Reproducible runs on the development branch

PSO, IWPSO, GA and Random accept a local random seed and a limit on objective calls.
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

These optimizers call the objective sequentially. They accept `mode="single"`, `mode="multithread"`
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

## Running the tests

From the repository root in a fresh virtual environment, run

```bash
python -m pip install ".[sklearn]" pytest pandas
python -m pytest -q
```

The CPU suite runs on Linux and Windows. The timing scripts in
`experiments/` run separately.

## Library Structure
```
|-- hyponic/
|   |-- hyponic.py
|   |-- search.py
|   |-- space.py
|   |
|   |-- metrics/
|   |   |-- classification.py
|   |   |-- regression.py
|   |   |-- decorators.py
|   |
|   |-- optimizers/
|   |   |-- base_optimizer.py
|   |   |-- random_search.py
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
|   |--config/
|   |   |-- sklearn_models.py
|-- examples/
    |-- datasets/
```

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
from sklearn.metrics import make_scorer

score = hp.f1_score(["cat", "dog"], ["dog", "dog"], pos_label="dog")
dog_f1 = make_scorer(hp.f1_score, pos_label="dog")
# Pass scoring=dog_f1 when constructing HypONIC.
```

`hp.confusion_matrix` is a diagnostic function. It keeps the HypONIC layout
`[[TP, FP], [FN, TN]]` and returns a matrix. Search objectives require a scalar.


## Features
*HypONIC* supports different nature inspired computing algorithms.
Please note that the library is currently under development and may contain a significant number of bugs and errors.
All algorithms are subject to further improvement.

SA, ABC, ACO, CS and GWO are experimental. They track the best evaluation
across the whole run, including initialization, and support both objective
directions. The current record refers to the surviving population. These
optimizers use NumPy's global RNG and accept an epoch limit. For a local
seed or an evaluation budget choose PSO, IWPSO, GA or Random.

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
- - [x] Cross-validation and optional refit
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

Under the hood, the decorator adds a `minmax` attribute to the function, which is later used by the optimizer to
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
