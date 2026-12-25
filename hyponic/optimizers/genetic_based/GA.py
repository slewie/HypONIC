from hyponic.optimizers.base_optimizer import GenerationalOptimizer

import numpy as np
import numexpr as ne


class GA(GenerationalOptimizer):
    """
    Genetic Algorithm(GA)

    Example
    ~~~~~~~
        >>> from hyponic.optimizers.genetic_based.GA import GA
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
        >>> ga = GA(epoch=40, population_size=100, verbose=True, early_stopping=4)
        >>> ga.solve(problem_dict)
        >>> print(ga.get_best_score())
        >>> print(ga.get_best_solution())
    """

    def __init__(self, epoch: int = 10, population_size: int = 10, minmax: str = None,
                 verbose: bool = False, mode: str = 'single', n_workers: int = 4, early_stopping: int | None = None,
                 *, seed: int | None = None, max_evals: int | None = None, **kwargs):
        """
        :param seed: seed for the local generator, reset on each solve
        :param max_evals: cap on objective calls, including the initial population
        :param epoch: number of iterations
        :param population_size: number of individuals in the population
        :param minmax: 'min' or 'max', depending on whether the problem is a minimization or maximization problem
        :param verbose: whether to print the progress, default is False
        :param mode: 'single' or 'multithread', depending on whether to use multithreading or not
        :param n_workers: number of workers to use in multithreading mode
        :param early_stopping: number of epochs to wait before stopping the optimization process. If None, then early
        stopping is not used
        """
        super().__init__(minmax=minmax, seed=seed, max_evals=max_evals, **kwargs)
        self.epoch = epoch
        self.population_size = population_size
        self.verbose = verbose
        self.mode = mode
        self.n_workers = n_workers
        self.early_stopping = early_stopping

        self.population = None
        self.scores = None
        self.best_score = None
        self.best_solution = None

    def initialize(self, problem_dict):
        super().initialize(problem_dict)

        self.population = self.coords
        self.scores = self._evaluate_population(self.population)

        best_idx = self._argminmax()(self.scores)
        self.best_score = self.scores[best_idx]
        self.best_solution = self.population[best_idx]

    def evolve(self, epoch):
        size = self._batch_size()
        next_population = np.empty((size, self.dimensions))

        # In a partial last batch, spend the remaining calls on offspring.
        elite = int(size == self.population_size)
        if elite:
            next_population[0] = self.population[self._argminmax()(self.scores)]

        # Roulette Wheel Selection
        fitness = self.scores - np.min(self.scores) if self.minmax == 'min' else np.max(self.scores) - self.scores
        fitness[~np.isfinite(self.scores)] = 0.0
        total_fitness = np.sum(fitness)
        if total_fitness == 0:
            probs = np.isfinite(self.scores) / np.isfinite(self.scores).sum()
        else:
            probs = fitness / total_fitness
        cum_probs = np.cumsum(probs)

        # Crossover and mutation
        for i in range(elite, size):
            # Select two parents using roulette wheel selection
            parent1_idx = np.searchsorted(cum_probs, self.rng.random())
            parent2_idx = np.searchsorted(cum_probs, self.rng.random())

            # Single point crossover
            crossover_point = self.rng.integers(1, self.dimensions)

            next_population[i, :crossover_point] = self.population[parent1_idx, :crossover_point]
            next_population[i, crossover_point:] = self.population[parent2_idx, crossover_point:]

            # Mutation
            mutation_strength = ne.evaluate("0.5 * (ub - lb)", local_dict={"ub": self.ub, "lb": self.lb})

            next_population[i] += self._mutation(mutation_strength)
            next_population[i] = np.clip(next_population[i], self.lb, self.ub)

        # evaluate the new population
        next_scores = self._evaluate_population(next_population)
        if not np.isfinite(next_scores).any():
            return

        # update the best solution and score
        best_idx = self._argminmax()(next_scores)
        if self._minmax()(next_scores) < self._minmax()(self.scores):
            self.best_solution = next_population[best_idx]
            self.best_score = next_scores[best_idx]

        # replace the old population with the new one
        self.population = next_population
        self.scores = next_scores

    def _mutation(self, strength):
        return self.rng.normal(0, strength, size=self.dimensions)

    def get_best_score(self):
        return self.best_score

    def get_best_solution(self):
        return self.best_solution

    def get_current_best_score(self):
        return self._minmax()(self.scores)

    def get_current_best_solution(self):
        return self.population[self._argminmax()(self.scores)]
