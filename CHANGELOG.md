# Changelog

## Unreleased

- Added `Study.ask` and `Study.tell` for generation-based search. Feedback is
  applied in trial ID order. Results count evaluated calls separately from
  proposals filled from cache or cancelled before execution.
- Added bounded process execution with the `parallel` extra and async
  evaluation through `minimize_async`.
- Added an optional single-writer SQLite journal for reservations, charge
  reconciliation, deterministic caching and recovery without repeating calls.

## 0.2.0

### Function search

- Added `hyponic.minimize`, named continuous and discrete dimensions, and Random
  search without replacement for finite spaces.
- Added local seeds, call budgets and counters for Random, PSO, IWPSO and GA.
  Initialization counts toward the budget. Partial generations are supported.
- Corrected best-solution tracking, per-particle records, GA selection,
  objective direction and history across repeated runs.

### Model selection

- Evaluate candidates on shared validation folds using fresh estimator clones.
  Added sklearn scoring, per-fold results, fit counts and cached refitting.
- Fixed probability column ordering, binary label handling and regression metrics.
  Precomputed kernels use training columns for each validation fold.

### Migration from 0.1.1

- Install `hyponic[sklearn]` for estimator search or `hyponic[plot]` to plot
  histories. Both extras can be combined as `hyponic[sklearn,plot]`.
- Compare new results against a fresh baseline. The score returned by
  `optimize` now measures validation performance. Keep a separate test set.
  Use `cv` to choose splits and `refit=True` to fit the winner immediately.
  Retrieve it with `get_optimized_model()`. The input estimator stays unchanged.
- Choose either `metric` or `scoring`. For label-only classifiers use accuracy.
  Cross-entropy requires probabilities. Set `pos_label` for string labels.
- Replace `pop_size` with `population_size`. Unknown optimizer options raise
  an error. For reproducible runs pass `seed` directly to a supported optimizer
  and seed stochastic estimators separately.
- Build from a checkout with `python -m build` and install with pip. Metadata
  now lives in `pyproject.toml`.
