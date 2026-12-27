from math import gamma, pi, sin

import numpy as np

from hyponic.optimizers.population import PopulationOptimizer, nonnegative

# Mantegna's symmetric flight, with standard normal denominator.
_BETA = 1.5
_SIGMA = (
    gamma(1 + _BETA)
    * sin(pi * _BETA / 2)
    / (gamma((1 + _BETA) / 2) * _BETA * 2 ** ((_BETA - 1) / 2))
) ** (1 / _BETA)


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

    def _reset_results(self):
        super()._reset_results()
        self.cuckoo_coords = None

    def _before_initialization(self):
        super()._before_initialization()
        self.pa = nonnegative(self.pa, "pa")
        if self.pa > 1:
            raise ValueError("pa must be in [0, 1]")
        self._scale = nonnegative(self.alpha, "alpha") * nonnegative(self.k, "k")
        if not np.isfinite(self._scale):
            raise ValueError("alpha * k must be finite")

    def _levy_flight(self, x):
        if not self._scale:
            return x.copy()
        delta = x - self.best_solution
        if not np.any(delta):
            # A record nest (including a singleton) still needs room to explore.
            delta = self.intervals * 0.1
        u = self.rng.normal(size=self.dimensions) * _SIGMA
        v = np.maximum(
            np.abs(self.rng.normal(size=self.dimensions)), np.finfo(float).eps
        )
        with np.errstate(over="ignore"):
            step = u / v ** (1 / _BETA)
            return np.clip(x + (step * delta) * self._scale, self.lb, self.ub)

    def evolve(self, current_epoch):
        size = len(self.coords)
        source = self.coords[self.rng.integers(size)]
        self.cuckoo_coords = self._levy_flight(source)
        nest = self.rng.integers(size)
        score = self._evaluate(self.cuckoo_coords)
        if self._is_better(score, self.fitness[nest]):
            self.coords[nest] = self.cuckoo_coords
            self.fitness[nest] = score

        # Preserve the expected discovery rate even when pa * size < 1.
        count = min(self.rng.binomial(size, self.pa), self._batch_size())
        if count:
            for i in self._ranked(self.fitness, worst_first=True)[:count]:
                replacement = self.rng.uniform(self.lb, self.ub)
                score = self._evaluate(replacement)
                self.coords[i] = replacement
                self.fitness[i] = score
