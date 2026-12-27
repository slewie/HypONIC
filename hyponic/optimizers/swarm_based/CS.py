import numpy as np

from hyponic.optimizers.population import PopulationOptimizer


class CS(PopulationOptimizer):
    """
    Cuckoo Search (CS) algorithm

    Hyperparameters:
        + pa(float), default=0.25: probability of cuckoo's egg to be discovered
        + alpha(float), default=0.5: step size
        + k(float), default=1: Levy multiplication coefficient

    Example
    ~~~~~~~
    >>> from hyponic.optimizers.swarm_based.CS import CS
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
    >>> cs = CS(epoch=40, population_size=100, verbose=True, early_stopping=4)
    >>> cs.solve(problem_dict)
    >>> print(cs.get_best_score())
    >>> print(cs.get_best_solution())
    """

    def __init__(
        self,
        epoch: int = 10,
        population_size: int | None = None,
        minmax: str = None,
        verbose: bool = False,
        pa: float = 0.25,
        alpha: float = 0.5,
        k: float = 1,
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
        :param pa: probability of cuckoo's egg to be discovered
        :param alpha: step size
        :param k: Levy multiplication coefficient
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

        self.pa = pa
        self.alpha = alpha
        self.k = k

        self.cuckoo_coords = None

    def _epoch_limit(self):
        # Even a single cuckoo flight can constitute a full epoch.
        if self._run_limit is None:
            return self.epoch
        remaining = max(0, self._run_limit - self.population_size)
        return min(self.epoch, remaining)

    def _before_initialization(self):
        super()._before_initialization()
        if isinstance(self.pa, float) is False and isinstance(self.pa, int) is False:
            raise TypeError("pa should be a float or an integer")
        if not 0 <= self.pa <= 1:
            raise ValueError("pa must be in [0, 1]")
        if (
            isinstance(self.alpha, float) is False
            and isinstance(self.alpha, int) is False
        ):
            raise TypeError("alpha should be a float or an integer")
        if isinstance(self.k, float) is False and isinstance(self.k, int) is False:
            raise TypeError("k should be a float or an integer")

    def initialize(self, problem_dict):
        super().initialize(problem_dict)

        self.cuckoo_coords = self.rng.uniform(self.lb, self.ub, self.dimensions)

    def _levy_flight(self, x):
        u = self.rng.normal(size=self.dimensions)
        v = np.maximum(np.abs(self.rng.normal(size=self.dimensions)), 1e-12)
        return x + self.alpha * self.k * u / v ** (1 / 1.5) * (self.best_solution - x)

    def evolve(self, current_epoch):
        self.cuckoo_coords = np.clip(
            self._levy_flight(self.cuckoo_coords), self.lb, self.ub
        )
        nest = self.rng.integers(self.population_size)
        score = self._evaluate(self.cuckoo_coords)
        if self._is_better(score, self.fitness[nest]):
            self.coords[nest] = self.cuckoo_coords
            self.fitness[nest] = score

        count = int(self.pa * self.population_size)
        if count:
            order = np.argsort(self.fitness)
            worst = order[-count:] if self.minmax == "min" else order[:count]
            for i in worst[: self._batch_size()]:
                self.coords[i] = self.rng.uniform(self.lb, self.ub)
                self.fitness[i] = self._evaluate(self.coords[i])
