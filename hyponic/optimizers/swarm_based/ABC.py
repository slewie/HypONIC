import numpy as np

from hyponic.optimizers.population import PopulationOptimizer


class ABC(PopulationOptimizer):
    """
    Artificial Bee Colony (ABC) algorithm

    Hyperparameters:
        + limits(int), default=25: the number of trials before abandoning food source

    Example
    ~~~~~~~
    >>> from hyponic.optimizers.swarm_based.ABC import ABC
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
    >>> abc = ABC(epoch=40, population_size=100, verbose=True, early_stopping=4)
    >>> abc.solve(problem_dict)
    >>> print(abc.get_best_score())
    >>> print(abc.get_best_solution())
    """

    def __init__(
        self,
        epoch: int = 10,
        population_size: int | None = None,
        minmax: str = None,
        limits=25,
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
        :param mode: 'single' or 'multithread', depending on whether to use multithreading or not
        :param n_workers: number of workers to use in multithreading mode
        :param early_stopping: number of epochs to wait before stopping the optimization process. If None, then early
        stopping is not used
        :param limits: the number of trials before abandoning food source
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

        self.limits = limits
        self.trials = None

    def _before_initialization(self):
        super()._before_initialization()
        if type(self.limits) is not int or self.limits < 1:
            raise ValueError("limits should be a positive integer")

    def _reset_results(self):
        super()._reset_results()
        self.trials = self._axes = None

    def initialize(self, problem_dict):
        super().initialize(problem_dict)
        self.trials = np.zeros(len(self.coords), dtype=int)
        self._axes = np.flatnonzero(self.intervals)

    def _neighbor(self, i):
        if len(self.coords) == 1:
            return i
        k = self.rng.integers(len(self.coords) - 1)
        return k if k < i else k + 1

    def _visit(self, i):
        candidate = self.coords[i].copy()
        if self._axes.size:
            j = self.rng.choice(self._axes)
            other = self.coords[self._neighbor(i), j]
            if candidate[j] == other:
                # A collapsed source or a singleton has no differential step.
                candidate[j] = self.rng.uniform(self.lb[j], self.ub[j])
            else:
                with np.errstate(over="ignore"):
                    candidate[j] += self.rng.uniform(-1, 1) * (candidate[j] - other)
                candidate[j] = np.clip(candidate[j], self.lb[j], self.ub[j])
        score = self._evaluate(candidate)
        if self._is_better(score, self.fitness[i]):
            self.coords[i] = candidate
            self.fitness[i] = score
            self.trials[i] = 0
        else:
            self.trials[i] += 1

    def evolve(self, epoch):
        for i in range(self._batch_size()):
            self._visit(i)
        if not self._batch_size():
            return
        weights = self._preference_weights()
        onlookers = self.rng.choice(
            len(weights), self._batch_size(), p=weights / weights.sum()
        )
        for i in onlookers:
            self._visit(i)

        # Only abandon sources still stale after both groups have visited.
        stale = np.flatnonzero(self.trials >= self.limits)
        for i in stale[: self._batch_size()]:
            scout = self.rng.uniform(self.lb, self.ub)
            score = self._evaluate(scout)
            self.coords[i] = scout
            self.fitness[i] = score
            self.trials[i] = 0
