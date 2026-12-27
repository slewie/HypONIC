from math import exp

import numpy as np

from hyponic.optimizers.population import PopulationOptimizer


class SA(PopulationOptimizer):
    """
    Simulated Annealing

    Example
    ~~~~~~~
    >>> from hyponic.optimizers.physics_based.SA import SA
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
    >>> sa = SA(epoch=40, population_size=100, verbose=True, early_stopping=4)
    >>> sa.solve(problem_dict)
    >>> print(sa.get_best_score())
    >>> print(sa.get_best_solution())
    """

    def __init__(
        self,
        epoch: int = 10,
        population_size: int | None = None,
        minmax: str = None,
        verbose: bool = False,
        mode: str = "single",
        n_workers: int = 4,
        early_stopping: int | None = None,
        *,
        seed=None,
        max_evals=None,
        **kwargs,
    ):
        """
        :param seed: local random seed, reset on each solve
        :param max_evals: objective call limit, including initialization
        :param epoch: number of iterations
        :param population_size: number of individuals in the population
        :param minmax: 'min' or 'max', depending on whether the problem is a minimization or maximization problem
        :param verbose: whether to print the progress, default is False
        :param mode: 'single' or 'multithread', both execute sequentially
        :param n_workers: positive worker count accepted for compatibility only
        :param early_stopping: number of epochs to wait before stopping the optimization process. If None, then early
        stopping is not used
        """
        super().__init__(
            population_size=population_size,
            minmax=minmax,
            seed=seed,
            max_evals=max_evals,
            **kwargs,
        )
        self.epoch = epoch
        self.verbose = verbose
        self.mode = mode
        self.n_workers = n_workers
        self.early_stopping = early_stopping

    def _accept_move(self, score, previous, temperature):
        if score in (np.inf, -np.inf):
            return False
        if score == previous or self._is_better(score, previous):
            return True
        # The candidate is worse in the configured direction. A gap too
        # large to represent as a float has effectively zero probability.
        # A mixed subtraction rounds the integer first. At and above 2**53
        # even a gap of one can disappear. Integral floats convert exactly.
        if (
            isinstance(score, int)
            and isinstance(previous, float)
            and previous.is_integer()
        ):
            previous = int(previous)
        elif (
            isinstance(previous, int)
            and isinstance(score, float)
            and score.is_integer()
        ):
            score = int(score)
        try:
            probability = exp(-abs(score - previous) / temperature)
        except OverflowError:
            return False
        return self.rng.random() < probability

    def evolve(self, current_epoch):
        # Cool over the epochs reachable under the call budget.
        temperature = max(0.01, 1 - current_epoch / max(1, self._run_epochs - 1))
        active = self.coords[: self._batch_size()]
        steps = self.rng.uniform(-0.1, 0.1, active.shape) * self.intervals
        with np.errstate(over="ignore"):
            candidates = np.clip(active + temperature * steps, self.lb, self.ub)
        for i, candidate in enumerate(candidates):
            score = self._evaluate(candidate)
            if self._accept_move(score, self.fitness[i], temperature):
                self.coords[i] = candidate
                self.fitness[i] = score
