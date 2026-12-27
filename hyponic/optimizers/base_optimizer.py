from abc import ABC, abstractmethod
from warnings import warn
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from hyponic.utils.history import History
import time


class BaseOptimizer(ABC):
    """
    Base class for all optimizers. All optimizers should inherit from this class
    """

    # Legacy optimizers may call the objective from their current-best getters.
    tracks_current_best = False

    def __init__(self, *, population_size=None, **kwargs):
        if kwargs.get("seed") is not None or kwargs.get("max_evals") is not None:
            raise ValueError(f"{type(self).__name__} does not support seed or max_evals")
        if "pop_size" in kwargs:
            if population_size is not None:
                raise TypeError("Pass only one of pop_size and population_size")
            warn("pop_size is deprecated. Use population_size.", DeprecationWarning, stacklevel=3)
            population_size = kwargs.pop("pop_size")
        if kwargs:
            raise TypeError(f"Unknown optimizer options: {sorted(kwargs)}")
        self.epoch = None
        self.population_size = 10 if population_size is None else population_size

        self.function = None
        self.lb = None
        self.ub = None
        self.minmax = None

        self.intervals = None
        self.dimensions = None
        self.verbose = None
        self.mode = None
        self.n_workers = None

        self.coords = None
        self.history = None
        self.early_stopping = None

    def reset_run(self):
        """Drop run state without changing the configured search options."""
        self.history = None
        self.coords = None
        self.function = None

    def _before_initialization(self):
        """
        This method checks if the problem definition is correct
        """
        if not isinstance(self.epoch, int) or self.epoch < 1:
            raise ValueError("epoch should be a positive integer")

        if type(self.population_size) is not int or self.population_size < 1:
            raise ValueError("population_size should be a positive integer")

        if self.mode not in ['single', 'multithread']:
            raise ValueError("mode should be either 'single' or 'multithread'")

        if self.n_workers < 1:  # TODO: n_workers can be -1, which means use all available cores
            raise ValueError("n_workers should be a positive integer")
        if self.early_stopping is not None:
            if not isinstance(self.early_stopping, int) or self.early_stopping < 1:
                raise ValueError("early_stopping should be a positive integer or None")

    def _check_initialization(self):
        """
        This method checks if the problem definition in initialization function is correct
        """
        if self.lb is None or self.ub is None:
            raise ValueError("lb and ub should be provided")

        if not isinstance(self.lb, np.ndarray) or not isinstance(self.ub, np.ndarray):
            raise ValueError("lb and ub should be numpy arrays")

        if self.lb.ndim != 1 or not self.lb.size:
            raise ValueError("Bounds must be nonempty one-dimensional arrays")
        if self.lb.shape != self.ub.shape:
            raise ValueError("lb and ub should have the same shape")

        if np.any(self.lb > self.ub):
            raise ValueError("lb should be less than ub")

        if self.minmax not in ['min', 'max']:
            raise ValueError("minmax should be either 'min' or 'max'")

        if self.function is None:
            raise ValueError("function should be provided")

        if not callable(self.function):
            raise ValueError("function should be callable")

    def initialize(self, problem_dict):
        """
        Initialize the optimizer with the problem dictionary

        :param problem_dict: dictionary containing the problem definition
        """
        self._before_initialization()
        # Unpack the problem dictionary
        self.minmax = problem_dict['minmax'] if self.minmax is None else self.minmax
        self.function = problem_dict["fit_func"]
        # Widen before subtraction and negation, including unsigned bounds.
        self.lb = np.array(problem_dict["lb"], dtype=float)
        self.ub = np.array(problem_dict["ub"], dtype=float)
        self._check_initialization()

        with np.errstate(over="ignore", invalid="ignore"):
            self.intervals = self.ub - self.lb
        if not np.all(np.isfinite(self.intervals)):
            raise ValueError("Bounds and interval widths must be finite")
        self.dimensions = len(self.lb)

        self._run_epochs = self._epoch_limit()
        self.history = History(optimizer=self, epoch=self._run_epochs, population_size=self.population_size)

        # Create the population
        self.coords = self._create_population()

    def _epoch_limit(self):
        return self.epoch

    def _epochs(self):
        return range(self._run_epochs)

    def _create_individual(self):
        """
        Create an individual

        :return: individual
        """
        return np.random.uniform(self.lb, self.ub, self.dimensions)

    def _create_population(self):
        """
        Create a population of size self.population_size
        This method can be parallelized using multithreading or multiprocessing(but multiprocessing doesn't work now)

        :return: population
        """
        coords = np.zeros((self.population_size, self.dimensions))
        if self.mode == 'multithread':
            with ThreadPoolExecutor(self.n_workers) as executor:
                list_executor = [executor.submit(self._create_individual) for _ in range(self.population_size)]
                for f in as_completed(list_executor):
                    coords[list_executor.index(f)] = f.result()
        else:
            coords = np.array([self._create_individual() for _ in range(self.population_size)])
        return coords

    @abstractmethod
    def evolve(self, current_epoch):
        """
        Evolve the population for one epoch

        :param current_epoch: current epoch number
        """
        pass

    @abstractmethod
    def get_best_score(self):
        """
        Get the best score of the current population

        :return: best score of the fitness function
        """
        pass

    @abstractmethod
    def get_best_solution(self):
        """
        Get the best solution of the current population

        :return: coordinates of the best solution
        """
        pass

    @abstractmethod
    def get_current_best_score(self):
        """
        Get the best score of the current population

        :return: current best score of the fitness function
        """
        pass

    @abstractmethod
    def get_current_best_solution(self):
        """
        Get the best solution of the current population

        :return: current coordinates of the best solution
        """
        pass

    def _minmax(self):
        """
        :return: the min or max function, depending on the minmax parameter
        """
        if self.minmax == 'min':
            return np.min
        return np.max

    def _argminmax(self):
        """
        :return: the argmin or argmax function, depending on the minmax parameter
        """
        if self.minmax == 'min':
            return np.argmin
        return np.argmax

    def solve(self, problem_dict, verbose=False):
        """
        Solve the problem

        :param problem_dict: dictionary containing the problem definition
        :param verbose: if True, prints the best score at each epoch

        :return: best coordinates and score
        """
        if verbose:
            self.verbose = True
        self.initialize(problem_dict)
        try:
            for current_epoch in self._epochs():
                start = time.time()
                self.evolve(current_epoch)
                end = time.time()
                if self.verbose:
                    print(f'Epoch: {current_epoch}, Best Score: {self.get_best_score()}')
                self.history.update_history(current_epoch, end - start)
                if self.history.is_early_stopping(current_epoch, self.early_stopping):
                    if self.verbose:
                        print(f'Early stopping at epoch {current_epoch}')
                    break
        finally:
            self.history.trim()
        return self.get_best_solution(), self.get_best_score()

    def get_history(self):
        """
        Get the history of the optimizer
        """
        if self.history is None:
            raise RuntimeError("No history available for this run")
        return self.history.get_history()

    def visualize_history_fitness(self):
        """
        Visualize the fitness history
        """
        self.history.visualize_fitness()

    def visualize_history_time(self):
        """
        Visualize the time history
        """
        self.history.visualize_time()


class _EvaluatedOptimizer(BaseOptimizer):
    """Share local draws and call accounting across numeric solvers."""

    tracks_current_best = True

    def __init__(self, *, minmax, seed, max_evals, **kwargs):
        super().__init__(**kwargs)
        self._direction = minmax
        self.minmax = minmax
        self.seed = seed
        self.max_evals = max_evals
        self.n_attempts = self.n_evals = self.n_failures = 0
        self._current_point = self._current_score = None

    def reset_run(self):
        super().reset_run()
        self._reset_results()
        self._current_point = self._current_score = None
        self.n_attempts = self.n_evals = self.n_failures = 0
        self._score_dtype = float

    @abstractmethod
    def _reset_results(self):
        """Clear algorithm-specific best scores and coordinates."""

    def _start(self, problem_dict):
        self.reset_run()
        if self.seed is not None and (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, (int, np.integer))
            or self.seed < 0
        ):
            raise ValueError("seed must be a non-negative integer or None")
        if self.max_evals is not None and (
            isinstance(self.max_evals, bool)
            or not isinstance(self.max_evals, (int, np.integer))
            or self.max_evals < 1
        ):
            raise ValueError("max_evals must be a positive integer or None")
        self.rng = np.random.default_rng(self.seed)
        self._run_limit = self._evaluation_limit(problem_dict)
        self.minmax = self._direction
        super().initialize(problem_dict)
        return self.coords

    def _evaluation_limit(self, problem_dict):
        return None if self.max_evals is None else int(self.max_evals)

    def _epoch_limit(self):
        if self._run_limit is None:
            return self.epoch
        # The initial batch consumes the first population_size calls.
        return min(self.epoch, (self._run_limit - 1) // self.population_size)

    def _batch_size(self):
        if self._run_limit is None:
            return self.population_size
        return min(self.population_size, self._run_limit - self.n_evals)

    def _create_population(self):
        # Draw once in row order, independent of thread scheduling.
        return self.rng.uniform(self.lb, self.ub, size=(self._batch_size(), self.dimensions))

    def _evaluate(self, point):
        """Charge a call before invoking the objective, even if it raises."""
        self.n_attempts += 1
        if self._run_limit is not None and self.n_evals >= self._run_limit:
            raise RuntimeError("Evaluation budget exhausted")
        self.n_evals += 1
        try:
            # Callbacks can retain or modify their input independently.
            score = self.function(point.copy())
            if isinstance(score, (int, np.integer)):
                # NumPy can silently round mixed integer/float populations.
                score = int(score)
                if abs(score) > 2**53:
                    self._score_dtype = object
                return score
            score = float(score)
        except Exception:
            self.n_failures += 1
            raise
        if not np.isfinite(score):
            self.n_failures += 1
            return np.inf if self.minmax == "min" else -np.inf
        return score

    def _is_better(self, score, incumbent):
        return score < incumbent if self.minmax == "min" else score > incumbent


class GenerationalOptimizer(_EvaluatedOptimizer):
    """Run one initial population followed by at most one batch per epoch."""

    def initialize(self, problem_dict):
        population = self._start(problem_dict)
        self._evaluate_population(population, initial=True)

    def evolve(self, current_epoch):
        self._evaluate_population(self._propose(), initial=False)

    @abstractmethod
    def _propose(self):
        """Draw one generation without evaluating the objective."""

    @abstractmethod
    def _accept(self, population, scores, initial):
        """Apply one complete generation in proposal order."""

    def _evaluate_population(self, population, initial):
        failures = self.n_failures
        scores = [self._evaluate(point) for point in population]
        self._finish_batch(population, scores, self.n_failures - failures, initial)

    def _finish_batch(self, population, scores, failed, initial):
        if initial and failed == len(scores):
            raise ValueError("No finite objective value in the initial population")
        scores = np.array(scores, dtype=self._score_dtype)
        if failed == len(scores):
            self._current_point = self._current_score = None
        else:
            index = self._argminmax()(scores)
            self._current_score = scores.item(index)
            self._current_point = population[index].copy()
        self._accept(population, scores, initial)
        if initial:
            self.history.record_initial_best()

    def get_current_best_score(self):
        """Return None if the last completed batch has no finite score."""
        return self._current_score

    def get_current_best_solution(self):
        """Return an independent copy of the last batch winner, if any."""
        return None if self._current_point is None else self._current_point.copy()
