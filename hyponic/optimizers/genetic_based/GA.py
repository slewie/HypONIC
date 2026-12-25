from fractions import Fraction

import numpy as np

from hyponic.optimizers.base_optimizer import GenerationalOptimizer


class GA(GenerationalOptimizer):
    """
    Genetic Algorithm(GA)

    Example
    ~~~~~~~
        >>> from hyponic.optimizers.genetic_based.GA import GA
        >>> import numpy as np
        >>>
        >>> def sphere(x):
        >>>     return np.sum(x ** 2)
        >>>
        >>> problem_dict = {
        >>>     'fit_func': sphere,
        >>>     'lb': [-5.12, -5, -14, -6, -0.9],
        >>>     'ub': [5.12, 5, 14, 6, 0.9],
        >>>     'minmax': 'min'
        >>> }
        >>>
        >>> ga = GA(epoch=40, population_size=100, verbose=True, early_stopping=4)
        >>> ga.solve(problem_dict)
        >>> print(ga.get_best_score())
        >>> print(ga.get_best_solution())
    """

    def __init__(self, epoch: int = 10, population_size: int = 10, minmax: str = None,
                 verbose: bool = False, mode: str = 'single', n_workers: int = 4, early_stopping: int | None = None,
                 *, seed: int | None = None, max_evals: int | None = None, **kwargs):
        """
        :param seed: seed for the local generator, reset on each solve
        :param max_evals: cap on objective calls, including the initial population
        :param epoch: number of iterations
        :param population_size: number of individuals in the population
        :param minmax: 'min' or 'max', depending on whether the problem is a minimization or maximization problem
        :param verbose: whether to print the progress, default is False
        :param mode: 'single' or 'multithread', depending on whether to use multithreading or not
        :param n_workers: number of workers to use in multithreading mode
        :param early_stopping: number of epochs to wait before stopping the optimization process. If None, then early
        stopping is not used
        """
        super().__init__(minmax=minmax, seed=seed, max_evals=max_evals, **kwargs)
        self.epoch = epoch
        self.population_size = population_size
        self.verbose = verbose
        self.mode = mode
        self.n_workers = n_workers
        self.early_stopping = early_stopping
        self._reset_results()

    def _reset_results(self):
        self.population = None
        self.scores = None
        self.best_score = None
        self.best_solution = None

    def initialize(self, problem_dict):
        self._reset_results()
        super().initialize(problem_dict)

        self.population = self.coords
        self.scores = self._evaluate_population(self.population)

        self.best_score = self.get_current_best_score()
        self.best_solution = self.get_current_best_solution()
        self.history.record_initial_best()

    def _selection_probabilities(self):
        """Linear roulette weights relative to the worst finite parent."""
        if self.scores.dtype == object:
            # Subtract exactly before converting ratios to probabilities. Large
            # neighboring integers can otherwise become indistinguishable.
            valid = np.array([isinstance(x, int) or np.isfinite(x) for x in self.scores])
            values = [Fraction(x) for x in self.scores[valid]]
            worst = max(values) if self.minmax == "min" else min(values)
            distances = [abs(x - worst) for x in values]
            total = sum(distances)
            if not total:
                return valid / valid.sum()
            weights = np.zeros(len(self.scores))
            weights[valid] = [float(d / total) for d in distances]
            return weights

        valid = np.isfinite(self.scores)
        values = self.scores[valid]
        # Scale before subtraction to avoid overflow across the float range.
        scale = np.max(np.abs(values))
        if scale:
            values = values / scale
        weights = np.zeros_like(self.scores, dtype=float)
        if self.minmax == "min":
            weights[valid] = values.max() - values
        else:
            weights[valid] = values - values.min()
        total = weights.sum()
        if total == 0:
            return valid / valid.sum()
        return weights / total

    def evolve(self, epoch):
        # Keep the elite in the parent pool without charging another evaluation.
        if self._is_better(self.best_score, self.get_current_best_score()):
            worst = np.argmax(self.scores) if self.minmax == "min" else np.argmin(self.scores)
            self.population[worst] = self.best_solution
            self.scores[worst] = self.best_score

        size = self._batch_size()
        parents = self.rng.choice(len(self.scores), size=(size, 2), p=self._selection_probabilities())
        offspring = np.empty((size, self.dimensions))
        strength = 0.5 * self.intervals
        for child, (first, second) in zip(offspring, parents):
            # A single gene can mutate but has no internal crossover point.
            split = self.rng.integers(1, self.dimensions) if self.dimensions > 1 else 1
            child[:split] = self.population[first, :split]
            child[split:] = self.population[second, split:]
            child += self._mutation(strength)
        np.clip(offspring, self.lb, self.ub, out=offspring)

        self.scores = self._evaluate_population(offspring)
        self.population = offspring
        current = self.get_current_best_score()
        if self._is_better(current, self.best_score):
            self.best_score = current
            self.best_solution = self.get_current_best_solution()

    def _mutation(self, strength):
        return self.rng.normal(0, strength, size=self.dimensions)

    def get_best_score(self):
        return self.best_score

    def get_best_solution(self):
        return None if self.best_solution is None else self.best_solution.copy()

    def get_current_best_score(self):
        if self.scores is None:
            return None
        return self.scores.item(self._argminmax()(self.scores))

    def get_current_best_solution(self):
        if self.scores is None:
            return None
        return self.population[self._argminmax()(self.scores)].copy()
