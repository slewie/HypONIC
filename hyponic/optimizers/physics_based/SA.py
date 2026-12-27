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
        :param mode: 'single' or 'multithread', depending on whether to use multithreading or not
        :param n_workers: number of workers to use in multithreading mode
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

    def evolve(self, current_epoch):
        temperature = max(0.01, 1 - current_epoch / self.epoch)
        steps = self.rng.uniform(-0.1, 0.1, self.coords.shape) * self.intervals
        candidates = np.clip(self.coords + temperature * steps, self.lb, self.ub)
        for i, candidate in enumerate(candidates[: self._batch_size()]):
            score = self._evaluate(candidate)
            previous = self.fitness[i]
            if (
                self._is_better(score, previous)
                or score == previous
                or (self.rng.random() < np.exp(-abs(score - previous) / temperature))
            ):
                self.coords[i] = candidate
                self.fitness[i] = score
