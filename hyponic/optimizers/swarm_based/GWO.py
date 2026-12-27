import numpy as np

from hyponic.optimizers.population import PopulationOptimizer


class GWO(PopulationOptimizer):
    """
    Grey Wolf Optimization (GWO) algorithm

    Example
    ~~~~~~~
    >>> from hyponic.optimizers.swarm_based.GWO import GWO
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
    >>> gwo = GWO(epoch=40, population_size=100, verbose=True, early_stopping=4)
    >>> gwo.solve(problem_dict)
    >>> print(gwo.get_best_score())
    >>> print(gwo.get_best_solution())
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
        a = 2 - current_epoch * (2 / self.epoch)

        for i in range(self._batch_size()):
            r1 = self.rng.random()
            r2 = self.rng.random()
            A = 2 * a * r1 - a
            C = 2 * r2

            D = np.abs(
                C * self.coords[self.rng.integers(0, self.population_size)]
                - self.coords[self.rng.integers(0, self.population_size)]
            )
            coords_new = np.clip(self.coords[i] + A * D, self.lb, self.ub)
            fitness_new = self._evaluate(coords_new)
            if self._is_better(fitness_new, self.fitness[i]):
                self.coords[i] = coords_new
                self.fitness[i] = fitness_new
