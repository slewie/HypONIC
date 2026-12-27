import numpy as np

from hyponic.optimizers.population import PopulationOptimizer, nonnegative


def _relative_logs(values):
    """Log weights relative to the maximum, including nearly equal trails."""
    peak = values.max()
    close = values >= peak * 0.5
    logs = np.empty(len(values))
    logs[close] = np.log1p((values[close] - peak) / peak)
    logs[~close] = np.log(values[~close]) - np.log(peak)
    return logs


class ACO(PopulationOptimizer):
    """
    Continuous ant search with a ranked archive and coordinate pheromones.

    Hyperparameters:
        + alpha(float), default=1: the importance of pheromone
        + beta(float), default=1: the importance of solution rank
        + rho(float), default=0.5: the pheromone evaporation rate
        + q(float), default=1: the pheromone intensity

    Example
    ~~~~~~~
    >>> from hyponic.optimizers.swarm_based.ACO import ACO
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
    >>> alpha = 1
    >>> beta = 1
    >>> rho = 0.5
    >>> q = 1
    >>>
    >>> aco = ACO(epoch=40, population_size=100, verbose=True, early_stopping=4, alpha=alpha, beta=beta, rho=rho, q=q)
    >>> aco.solve(problem_dict)
    >>> print(aco.get_best_score())
    >>> print(aco.get_best_solution())
    """

    def __init__(
        self,
        epoch: int = 10,
        population_size: int | None = None,
        minmax: str = None,
        alpha: float = 1,
        beta: float = 1,
        rho: float = 0.5,
        q: float = 1,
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
        :param alpha: the importance of pheromone
        :param beta: the importance of solution rank
        :param rho: the pheromone evaporation rate
        :param q: the pheromone intensity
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

        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q = q

        self.pheromone = None

    def _before_initialization(self):
        super()._before_initialization()
        for name in ("alpha", "beta", "rho", "q"):
            setattr(self, name, nonnegative(getattr(self, name), name))
        if self.rho > 1:
            raise ValueError("rho must be in [0, 1]")

    def _reset_results(self):
        super()._reset_results()
        self.pheromone = None

    def initialize(self, problem_dict):
        super().initialize(problem_dict)
        self.pheromone = np.ones_like(self.coords)
        self._update_pheromone()

    def _update_pheromone(self):
        ranks = self._preference_weights()
        deposit = self.q * (ranks[:, None] / ranks.max())
        self.pheromone = (1 - self.rho) * self.pheromone + self.rho * deposit

    def _probabilities(self, trail, ranks):
        mask = ranks > 0
        use_trail = self.alpha > 0 and np.any(trail[mask] > 0)
        if use_trail:
            mask &= trail > 0
        # A common factor cancels before weighting. Otherwise an extreme
        # exponent on a constant trail can erase all differences in rank.
        rank = ranks[mask]
        tau = trail[mask]
        alpha = self.alpha if use_trail and np.ptp(tau) else 0.0
        beta = self.beta if np.ptp(rank) else 0.0
        scale = max(1, alpha, beta)
        weights = np.zeros(len(ranks))
        with np.errstate(over="ignore", under="ignore"):
            logits = (beta / scale) * _relative_logs(rank)
            if alpha:
                logits += (alpha / scale) * _relative_logs(tau)
            weights[mask] = np.exp((logits - logits.max()) * scale)
            return weights / weights.sum()

    def _sample(self, n):
        ranks = self._preference_weights()
        donors = np.empty((n, self.dimensions), dtype=int)
        for j in range(self.dimensions):
            p = self._probabilities(self.pheromone[:, j], ranks)
            donors[:, j] = self.rng.choice(len(p), size=n, p=p)
        columns = np.arange(self.dimensions)
        centers = self.coords[donors, columns]
        trails = self.pheromone[donors, columns]
        # Draw continuous coordinates at the scale of the current archive.
        # A collapsed coordinate still needs a way to leave its sole value.
        points = np.empty_like(centers)
        for i, center in enumerate(centers):
            spread = np.sum(
                np.abs(self.coords - center) / (2 * len(self.coords)), axis=0
            )
            sigma = np.where(spread > 0, spread, 0.1 * self.intervals)
            with np.errstate(over="ignore"):
                points[i] = np.clip(self.rng.normal(center, sigma), self.lb, self.ub)
        return points, trails

    def evolve(self, epoch):
        candidates, inherited = self._sample(self._batch_size())
        scores = [self._evaluate(point) for point in candidates]
        all_scores = np.concatenate((self.fitness, np.asarray(scores, dtype=object)))
        keep = self._ranked(all_scores)[: len(self.coords)]
        self.coords = np.vstack((self.coords, candidates))[keep]
        self.fitness = all_scores[keep]
        self.pheromone = np.vstack((self.pheromone, inherited))[keep]
        self._update_pheromone()
