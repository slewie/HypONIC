import numpy as np

from hyponic.optimizers.population import PopulationOptimizer


class ACO(PopulationOptimizer):
    """
    Ant Colony Optimization (ACO)

    Hyperparameters:
        + alpha(float), default=1: the importance of pheromone
        + beta(float), default=1: the importance of heuristic information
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
        :param mode: 'single' or 'multithread', depending on whether to use multithreading or not
        :param n_workers: number of workers to use in multithreading mode
        :param early_stopping: number of epochs to wait before stopping the optimization process. If None, then early
        stopping is not used
        :param alpha: the importance of pheromone
        :param beta: the importance of heuristic information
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
        if self.alpha < 0:
            raise ValueError("alpha should be a positive float")
        if self.beta < 0:
            raise ValueError("beta should be a positive float")
        if self.rho < 0 or self.rho > 1:
            raise ValueError("rho should be a float between 0 and 1")
        if self.q < 0:
            raise ValueError("q should be a positive float")

    def initialize(self, problem_dict):
        super().initialize(problem_dict)

        self.pheromone = np.ones_like(self.coords)
        self._update_pheromone()

    def evolve(self, epoch):
        population = self.coords.copy()
        scores = self.fitness.copy()
        for i in range(self._batch_size()):
            ant = self.rng.uniform(self.lb, self.ub)
            for j in range(self.dimensions):
                distance = np.abs(ant[j] - self.coords[:, j]) + 1e-6
                weights = self.pheromone[:, j] ** self.alpha / distance**self.beta
                total = weights.sum()
                probs = weights / total if total else None
                ant[j] = self.rng.choice(self.coords[:, j], p=probs)
            scores[i] = self._evaluate(ant)
            population[i] = ant
        self.coords = population
        self.fitness = scores
        self._update_pheromone()

    def _update_pheromone(self):
        # Deposit by rank rather than dividing by zero or a signed objective.
        ranks = self._preference_weights()
        deposit = self.q * ranks[:, None] / ranks.max()
        self.pheromone = (1 - self.rho) * self.pheromone + self.rho * deposit
