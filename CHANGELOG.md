# Changelog

## 0.2.0

### Finite search

- Added optional duplicate repair and explicit starts on finite grids in
  `Study` and `minimize`. Added local, discrete genetic and hybrid search.
- Added measured constraints, forbidden configurations, trial origins and
  parent IDs. Journal replay restores readings and checks the search settings.
- Use `unique=True` for grids of discrete choices. Supply complete initial
  points with `initial` and exclude known invalid ones with `forbidden`.
  Measured violations still consume a slot and their reported cost.

### Function search

- Added `hyponic.minimize`, named continuous and discrete dimensions, and Random
  search without replacement for finite spaces.
- Added local seeds, evaluation budgets and counters for Random, PSO, IWPSO and GA.
  Initialization counts toward the budget. Partial generations are supported.
- Corrected best-solution tracking, per-particle records, GA selection,
  objective direction and history across repeated runs.
- Added local seeds, call limits and counters to the experimental SA, ABC,
  ACO, CS and GWO solvers. Pass `seed` directly to reproduce a run.
  Setting NumPy's global seed no longer controls these solvers. Initial
  draws and objective calls are sequential in both modes.
- Fixed annealing acceptance for large scores and ABC source selection
  and abandonment. ACO samples continuous coordinates, GWO uses ranked
  leaders, and CS can replace nests even in small populations. Search
  trajectories differ from previous versions.
- Review existing ACO settings when upgrading. `beta` now controls the
  preference for better solution ranks. Previously it was the exponent
  on inverse distance. Constant pheromone levels preserve rank weights
  even at large `alpha`.
- GWO retains a positive exploration coefficient on its final step.
  SA preserves small gaps between large integer and floating-point
  scores. CS handles extreme step scales before clipping to the bounds.

### Model selection

- Evaluate candidates on shared validation folds using fresh estimator clones.
  Added sklearn scoring, per-fold results, fit counts and cached refitting.
- Fixed probability column ordering, binary label handling and regression metrics.
  Precomputed kernels use training columns for each validation fold.

### Parallel evaluation and recovery

- Added `Study.ask` and `Study.tell` for generation-based search. Feedback is
  applied in trial ID order. Results count evaluated calls separately from
  proposals filled from cache or cancelled before execution.
- Added bounded process execution with the `parallel` extra and async
  evaluation through `minimize_async`.
- Added an optional single-writer SQLite journal for reservations, charge
  reconciliation, deterministic caching and recovery. Reconcile interrupted
  requests with the executor before resuming. A spending cap requires a
  reliable upper bound per call.

### Benchmarks and packaging

- Added a reproducible comparison of Random, IWPSO and Optuna TPE under
  fixed evaluation budgets and a synthetic source selection example.
- Added offline routing and llama.cpp benchmarks, including independent
  verification on two additional models. The source checkout also includes
  Triton matrix product tuning and a batched IWPSO experiment. GPU runtimes,
  example scripts and benchmark data stay outside the installed library.
- Switched to pyproject.toml and added checks for wheel and source installs.

### Migration from 0.1.1

- Python 3.10 or later is required. Function search needs NumPy and NumExpr.
  Install `hyponic[parallel]` for CPU workers. Estimator search and low-level
  `solve` still evaluate sequentially.
- For a Study, `max_evals` limits proposals, including initialization.
  `n_evals` counts evaluated calls, including failures. Cache hits and
  cancellations before dispatch consume a slot but add no calls.
- When moving from a development build, finish or reconcile old runs before
  switching. Use a fresh run ID for constrained journals written before the
  constraints-v2 format. Keep the same environment and settings for replay.
- Install `hyponic[sklearn]` for estimator search or `hyponic[plot]` to plot
  histories. Both extras can be combined as `hyponic[sklearn,plot]`.
- Compare new results against a fresh baseline. The score returned by
  `optimize` now measures validation performance. Keep a separate test set.
  Use `cv` to choose splits and `refit=True` to fit the winner immediately.
  Retrieve it with `get_optimized_model()`. The input estimator stays unchanged.
  Each candidate costs one fit per fold. Refitting adds one top-level fit,
  cached for later calls. Inspect `n_fits_` for the total.
- Choose a HypONIC `metric` or a scikit-learn `scoring` function. Scorers are
  maximized, including negative losses. For label-only classifiers use accuracy.
- For binary F1 with string labels, pass
  `scoring=make_scorer(hp.f1_score, pos_label="dog")` to `HypONIC`.
  See the [complete example](https://github.com/slewie/HypONIC/blob/main/README.md#binary-labels).
- Cross-entropy requires probabilities. During model search HypONIC uses
  the fitted estimator's `classes_` to identify probability columns.
  For direct calls to `hp.log_loss`, use `labels` to specify column order.
- Replace `pop_size` with `population_size`. Unknown optimizer options raise
  an error. For reproducible runs pass `seed` directly to a supported optimizer
  and seed stochastic estimators separately.
