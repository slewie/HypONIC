import numexpr as ne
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
        if not isinstance(self.limits, int) or self.limits < 1:
            raise ValueError("limits should be a positive integer")

    def initialize(self, problem_dict):
        super().initialize(problem_dict)
        self.trials = np.zeros(self.population_size)

    def _coordinate_update_phase(self, i, k):
        phi = self.rng.uniform(-1, 1, self.dimensions)
        new_coords = ne.evaluate(
            "coords + phi * (coords - new_coords)",
            local_dict={
                "coords": self.coords[i],
                "phi": phi,
                "new_coords": self.coords[k],
            },
        )
        new_coords = np.clip(new_coords, self.lb, self.ub)
        new_fitness = self._evaluate(new_coords)
        if self._is_better(new_fitness, self.fitness[i]):
            self.coords[i] = new_coords
            self.fitness[i] = new_fitness
            self.trials[i] = 0
        else:
            self.trials[i] += 1

    def _neighbor(self, i):
        if self.population_size == 1:
            return i
        k = self.rng.integers(self.population_size - 1)
        return k if k < i else k + 1

    def _employed_bees_phase(self):
        for i in range(self._batch_size()):
            self._coordinate_update_phase(i, self._neighbor(i))

    def _onlooker_bees_phase(self):
        weights = self._preference_weights()
        selected = self.rng.choice(
            self.population_size, self.population_size, p=weights / weights.sum()
        )
        for i in selected[: self._batch_size()]:
            self._coordinate_update_phase(i, self._neighbor(i))

    def _scout_bees_phase(self):
        for i in range(self.population_size):
            if not self._batch_size():
                break
            if self.trials[i] > self.limits:
                self.coords[i] = self.rng.uniform(self.lb, self.ub, self.dimensions)
                self.fitness[i] = self._evaluate(self.coords[i])
                self.trials[i] = 0

    def evolve(self, epoch):
        self._employed_bees_phase()
        self._onlooker_bees_phase()
        self._scout_bees_phase()
