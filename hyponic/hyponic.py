from collections.abc import Iterator
from copy import deepcopy
from functools import wraps
from warnings import warn

from hyponic.optimizers.swarm_based.PSO import IWPSO
from hyponic.metrics.decorators import METRICS_DICT
from hyponic.utils.problem_identifier import ProblemIdentifier, ProblemType
from hyponic import config

from typing import Callable

from hyponic.space import Space
from hyponic.search import solve_space
from hyponic.optimizers.base_optimizer import BaseOptimizer
import numpy as np


class HypONIC:
    """
    HypONIC (Hyperparameter Optimization using Nature-Inspired Computing)

    Main class for hyperparameter optimization.
    """

    def __init__(
        self,
        model,
        X,
        y,
        metric: Callable | str | None = None,
        optimizer=None,
        *,
        scoring=None,
        problem_type=None,
        cv=5,
        refit=False,
        **kwargs,
    ):
        self.model = model
        try:
            from sklearn.utils import indexable
            from sklearn.utils.validation import column_or_1d
        except ImportError as exc:
            raise ImportError("Model search requires hyponic[sklearn]") from exc
        self.X, self.y = indexable(X, column_or_1d(y))
        if not hasattr(self.X, "shape"):
            self.X = np.asarray(self.X)
        self.cv = cv
        self.refit = refit

        if metric is not None and scoring is not None:
            raise ValueError("Choose either metric or scoring")
        self.problem_type = ProblemIdentifier(
            self.y, problem_type, model
        ).get_problem_type()
        if scoring is not None:
            from sklearn.metrics import get_scorer

            self.metric = get_scorer(scoring) if isinstance(scoring, str) else scoring
            if not callable(self.metric):
                raise TypeError("scoring must be an sklearn scorer name or callable")
            self.minmax = "max"
        else:
            if metric is None:
                metric = {
                    ProblemType.REGRESSION: "mse",
                    ProblemType.BINARY_CLASSIFICATION: "binary_crossentropy",
                    ProblemType.MULTICLASS_CLASSIFICATION: "log_loss",
                }[self.problem_type]
            self.metric = (
                METRICS_DICT.get(metric) if isinstance(metric, str) else metric
            )
            if not callable(self.metric):
                raise ValueError(f"Unknown metric {metric!r}")
            if not hasattr(self.metric, "minmax"):
                warn("Undecorated metric defaults to minimization.", stacklevel=2)
            self.minmax = getattr(self.metric, "minmax", "min")
        self.scoring = scoring
        if kwargs.get("minmax") not in (None, self.minmax):
            raise ValueError("minmax conflicts with the metric direction")
        self.optimizer = (optimizer or IWPSO)(**kwargs)
        self._reset_search()

    def _reset_search(self):
        self.space_ = None
        self.splits_ = []
        self.n_fits_ = 0
        self.cv_results_ = {"params": [], "mean_test_score": [], "std_test_score": []}
        self.best_estimator_ = None
        self.best_index_ = None

        self._best_params = None
        self.metric_optimized = None

    @property
    def hyperparams_optimized(self):
        """Return a snapshot so callers cannot change the pending refit."""
        return deepcopy(self._best_params)

    @staticmethod
    def warn_not_optimized(func):
        """
        Decorator that warns if a method is called before optimization.
        """

        @wraps(func)
        def wrapper(*args, **kwargs):
            if args[0]._best_params is None:
                raise RuntimeError("Call optimize before requesting results")
            return func(*args, **kwargs)

        return wrapper

    def _splits(self):
        from sklearn.model_selection import check_cv

        # Snapshot one-shot splits once, including generators that reuse buffers.
        # Splitter objects still get a fresh split() call on every optimize().
        if isinstance(self.cv, Iterator) and not hasattr(self.cv, "split"):
            self.cv = tuple(
                (self._indices(train), self._indices(valid)) for train, valid in self.cv
            )
        splitter = check_cv(
            self.cv, self.y, classifier=self.problem_type != ProblemType.REGRESSION
        )
        splits = []
        for train, valid in splitter.split(self.X, self.y):
            train, valid = self._indices(train), self._indices(valid)
            if np.intersect1d(train, valid).size:
                raise ValueError("Training and validation indices overlap")
            splits.append((train, valid))
        if not splits:
            raise ValueError("cv must provide at least one split")
        return splits

    def _indices(self, indices):
        rows = np.asarray(indices)
        if rows.dtype.kind == "b" and rows.shape == self.y.shape:
            rows = np.flatnonzero(rows)
        if (
            rows.ndim != 1
            or not rows.size
            or rows.dtype.kind not in "iu"
            or np.any(rows < 0)
            or np.any(rows >= len(self.y))
        ):
            raise ValueError("Invalid training or validation indices")
        return rows.copy()

    @staticmethod
    def _pairwise(estimator):
        # sklearn 1.4 and 1.5 expose the same tag via a dictionary.
        if hasattr(estimator, "__sklearn_tags__"):
            from sklearn.utils import get_tags

            return get_tags(estimator).input_tags.pairwise
        return getattr(estimator, "_get_tags", dict)().get("pairwise", False)

    def _rows(self, indices, columns=None):
        if columns is not None:
            if self.X.shape != (len(self.y), len(self.y)):
                raise ValueError(
                    "A precomputed kernel or distance matrix must be square"
                )
            if hasattr(self.X, "iloc"):
                return self.X.iloc[indices, columns]
            return self.X[np.ix_(indices, columns)]
        if hasattr(self.X, "iloc"):
            return self.X.iloc[indices]
        return self.X[indices]

    def _new_estimator(self, params):
        from sklearn.base import clone

        # A deepcopy of a non-estimator can carry pre-fitted state into a fold.
        estimator = clone(self.model)
        if estimator is self.model:
            raise TypeError("The estimator must clone to an independent instance")
        estimator.set_params(**clone(params, safe=False))
        return estimator

    def _fit(self, estimator, X, y):
        self.n_fits_ += 1
        estimator.fit(X, y)
        return estimator

    def _evaluate_candidate(self, params):
        scores = []
        for train, valid in self.splits_:
            estimator = self._new_estimator(params)
            # Pairwise input depends on the candidate's kernel or metric.
            columns = train if self._pairwise(estimator) else None
            self._fit(estimator, self._rows(train, columns), self.y[train])
            scores.append(
                float(self._score(estimator, self._rows(valid, columns), self.y[valid]))
            )
        mean = float(np.mean(scores))
        self.cv_results_["params"].append(params)
        self.cv_results_["mean_test_score"].append(mean)
        self.cv_results_["std_test_score"].append(float(np.std(scores)))
        for fold, score in enumerate(scores):
            self.cv_results_[f"split{fold}_test_score"].append(score)
        return mean

    def _score(self, model, X, y):
        if self.scoring is not None:
            return self.metric(model, X, y)
        if getattr(self.metric, "requires_proba", False):
            if not callable(getattr(model, "predict_proba", None)):
                raise ValueError(
                    "This metric requires predict_proba. Use a probability model or metric='accuracy'."
                )
            return self.metric(y, model.predict_proba(X), labels=model.classes_)
        return self.metric(y, model.predict(X))

    def optimize(
        self,
        hyperparams: dict | None = None,
        verbose=False,
        models_config=config.sklearn_models.models_dict,
    ) -> (dict, float):
        """Select parameters by mean validation score on fixed splits.

        Pass only the training partition to HypONIC. Use a separate test set
        for the final estimate after selection.
        """
        self._reset_search()
        if isinstance(self.optimizer, BaseOptimizer):
            self.optimizer.reset_run()
        if hyperparams is None:
            if models_config is config.sklearn_models.models_dict:
                self.splits_ = self._splits()
                hyperparams = config.sklearn_models.default_space(
                    self.model,
                    min_train_size=min(len(train) for train, _ in self.splits_),
                )
            else:
                hyperparams = models_config.get(str(type(self.model)), {})
        space = Space(hyperparams)
        if hasattr(self.model, "get_params"):
            unknown = space.dimensions.keys() - self.model.get_params(deep=True).keys()
            if unknown:
                raise ValueError(f"Unknown estimator parameters: {sorted(unknown)}")
        self.space_ = space
        if not self.splits_:
            self.splits_ = self._splits()
        for i in range(len(self.splits_)):
            self.cv_results_[f"split{i}_test_score"] = []

        params, score = solve_space(
            self.optimizer, space, self._evaluate_candidate, self.minmax, verbose
        )
        self._best_params = params
        self.metric_optimized = score
        self.best_index_ = self.cv_results_["mean_test_score"].index(score)
        if self.refit:
            self.get_optimized_model()
        return self.hyperparams_optimized, score

    @warn_not_optimized
    def get_optimized_model(self):
        """Fit one independent model on all supplied rows and cache it."""
        if self.best_estimator_ is None:
            self.best_estimator_ = self._fit(
                self._new_estimator(self._best_params), self.X.copy(), self.y.copy()
            )
        return self.best_estimator_

    @warn_not_optimized
    def get_optimized_parameters(self) -> dict:
        return self.hyperparams_optimized

    @warn_not_optimized
    def get_optimized_metric(self) -> float:
        return self.metric_optimized

    @warn_not_optimized
    def visualize_history_fitness(self):
        self.optimizer.visualize_history_fitness()

    @warn_not_optimized
    def visualize_history_time(self):
        self.optimizer.visualize_history_time()
