from warnings import warn

from hyponic.optimizers.swarm_based.PSO import IWPSO
from hyponic.metrics.decorators import METRICS_DICT
from hyponic.utils.problem_identifier import ProblemIdentifier, ProblemType
from hyponic import config

from typing import Callable

from hyponic.space import Space
from functools import partial
import numpy as np


class HypONIC:
    """
    HypONIC (Hyperparameter Optimization using Nature-Inspired Computing)

    Main class for hyperparameter optimization.
    """

    def __init__(self, model, X, y, metric: Callable | str | None = None, optimizer=None, *,
                 scoring=None, problem_type=None, **kwargs):
        self.model = model
        try:
            self.X = np.array(X)
            self.y = np.ravel(np.array(y))
        except Exception as e:
            raise Exception(f"X and y must be convertible to numpy array. Error: {e}")

        if metric is not None and scoring is not None:
            raise ValueError("Choose either metric or scoring")
        self.problem_type = ProblemIdentifier(self.y, problem_type, model).get_problem_type()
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
            self.metric = METRICS_DICT.get(metric) if isinstance(metric, str) else metric
            if not callable(self.metric):
                raise ValueError(f"Unknown metric {metric!r}")
            if not hasattr(self.metric, "minmax"):
                warn("Undecorated metric defaults to minimization.", stacklevel=2)
            self.minmax = getattr(self.metric, "minmax", "min")
        self.scoring = scoring
        self.optimizer = (optimizer or IWPSO)(**kwargs)

        self.hyperparams_optimized = None
        self.metric_optimized = None

    @staticmethod
    def warn_not_optimized(func):
        """
        Decorator that warns if a method is called before optimization.
        """

        def wrapper(*args, **kwargs):
            if args[0].hyperparams_optimized is None:
                raise Exception("Model is not optimized yet. Please call optimize method first")
            return func(*args, **kwargs)

        return wrapper

    def _fitness_wrapper(self, dimensions_names: list, mapping_funcs: dict, values: list) -> float:
        # Map back to original space
        hyperparams = {
            dim: mapping_funcs[dim](val) for dim, val in zip(dimensions_names, values)
        }

        self.model.set_params(**hyperparams)
        self.model.fit(self.X, self.y)

        return self._score(self.model, self.X, self.y)

    def _score(self, model, X, y):
        if self.scoring is not None:
            return self.metric(model, X, y)
        if getattr(self.metric, "requires_proba", False):
            if not callable(getattr(model, "predict_proba", None)):
                raise ValueError("This metric requires predict_proba. Use a probability model or metric='accuracy'.")
            return self.metric(y, model.predict_proba(X), labels=model.classes_)
        return self.metric(y, model.predict(X))

    def optimize(self, hyperparams: dict | None = None, verbose=False,
                 models_config=config.sklearn_models.models_dict) -> (dict, float):
        print(self.model.__class__)
        if hyperparams is None:
            hyperparams = models_config.get(str(self.model.__class__), dict())

        # Create a space for hyperparameters
        hyperspace = Space(hyperparams)
        if verbose:
            print("Successfully created a space for hyperparameters optimization")
            print(f"Using {self.optimizer.__class__.__name__} optimizer")
            print(f"Metric {getattr(self.metric, '__name__', self.scoring)} is subject to {self.minmax}imization")
            print(hyperspace)

        # Map hyperparameters to continuous space
        mappings_with_bounds = hyperspace.get_continuous_mappings(origins=0)  # Make that all dimensions start from 0

        # Split mappings and bounds
        mapping_funcs = {}

        low_bounds = []
        highs_bounds = []

        for name in hyperspace.dimensions_names:
            mapping, (low, high) = mappings_with_bounds[name]

            mapping_funcs[name] = mapping
            low_bounds.append(low)
            highs_bounds.append(high)

        paramspace = {
            "fit_func": partial(self._fitness_wrapper, hyperspace.dimensions_names, mapping_funcs),
            "lb": low_bounds,
            "ub": highs_bounds,
            "minmax": self.minmax
        }

        hyperparams_optimized, metric_optimized = self.optimizer.solve(paramspace, verbose=verbose)

        # Map back to the original space
        hyperparams_optimized = {
            dim: mapping_funcs[dim](val) for dim, val in zip(hyperspace.dimensions_names, hyperparams_optimized)
        }

        self.hyperparams_optimized = hyperparams_optimized
        self.metric_optimized = metric_optimized

        return hyperparams_optimized, metric_optimized

    @warn_not_optimized
    def get_optimized_model(self):
        self.model.set_params(**self.hyperparams_optimized)
        self.model.fit(self.X, self.y)
        return self.model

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
