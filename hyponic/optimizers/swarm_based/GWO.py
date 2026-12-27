import numpy as np

from hyponic.optimizers.population import PopulationOptimizer


class GWO(PopulationOptimizer):
    """
    Grey Wolf Optimization (GWO) using up to three current leaders.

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

    def _leaders(self):
        order = self._ranked(self.fitness)
        leaders = [i for i in order if self.fitness[i] not in (np.inf, -np.inf)][:3]
        if not leaders:
            return self.best_solution[None, :].copy()
        return self.coords[leaders]

    def _propose(self, epoch):
        n = self._batch_size()
        leaders = self._leaders()
        # Use the left endpoints of T equal intervals. At a=0 every wolf
        # would evaluate the same leader mean, even for an entire batch.
        a = 2.0 * (1 - epoch / self._run_epochs)
        shape = (len(leaders), n, self.dimensions)
        A = a * (2 * self.rng.random(shape) - 1)
        C = 2 * self.rng.random(shape)
        # Coordinate-wise scaling preserves the update around zero and
        # keeps C*leader and the sum of three pulls representable.
        scale = np.maximum(1, np.maximum(np.abs(self.lb), np.abs(self.ub)))
        reference = leaders[:, None, :] / scale
        distances = np.abs(C * reference - self.coords[:n] / scale)
        step = (reference - A * distances).mean(axis=0)
        return np.clip(step, self.lb / scale, self.ub / scale) * scale

    def evolve(self, current_epoch):
        # All wolves use the same snapshot. The separate record survives
        # even when every member of this generation moves to a worse point.
        candidates = np.clip(self._propose(current_epoch), self.lb, self.ub)
        scores = [self._evaluate(point) for point in candidates]
        self.coords[: len(candidates)] = candidates
        self.fitness[: len(candidates)] = scores
