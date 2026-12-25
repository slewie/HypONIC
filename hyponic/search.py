"""Function search and the shared adapter from named spaces to optimizers."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from hyponic.optimizers.genetic_based.GA import GA
from hyponic.optimizers.random_search import Random
from hyponic.optimizers.swarm_based.PSO import IWPSO, PSO
from hyponic.space import Space


@dataclass(frozen=True)
class SearchResult:
    best_params: dict
    best_value: int | float
    n_evals: int
    n_failures: int


def solve_space(optimizer, space, objective, direction, verbose=False):
    """Decode each point exactly as it will be decoded for the result."""
    low, high = space.bounds

    def evaluate(point):
        return objective(space.map_to_original_space(point))

    point, value = optimizer.solve(
        {
            "fit_func": evaluate,
            "lb": low,
            "ub": high,
            "minmax": direction,
            "space": space,
        },
        verbose=verbose,
    )
    return space.map_to_original_space(point), value


@dataclass(frozen=True)
class Trial:
    id: int
    params: dict
    seed: int
    status: str = "pending"
    value: int | float | None = None
    error: str | None = None
    started_at: float | None = None
    duration: float | None = None


_METHODS = {"iwpso": IWPSO, "pso": PSO, "ga": GA, "random": Random}


class Study:
    """Coordinate a single minimization. Only the coordinator calls ask and tell."""

    def __init__(self, space, *, method="iwpso", max_evals=100, seed=None, **options):
        if isinstance(method, str):
            method = _METHODS.get(method.lower())
        if method not in _METHODS.values():
            raise ValueError(f"Unknown method. Choose from {', '.join(_METHODS)}")
        if max_evals is None:
            raise ValueError("max_evals must be a positive integer")
        if options.get("minmax") not in (None, "min"):
            raise ValueError("minimize requires minmax='min'")
        self.space = space if isinstance(space, Space) else Space(space)
        options.setdefault("epoch", int(max_evals))
        self._solver = method(seed=seed, max_evals=max_evals, **options)
        low, high = self.space.bounds
        # The optimizer only proposes and accepts batches here. It never calls a worker.
        self._points = self._solver._start(
            {
                "fit_func": self._external,
                "lb": low,
                "ub": high,
                "minmax": "min",
                "space": self.space,
            }
        )
        self._seeds = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        self._trials = {}
        self._offset = self._received = self._generation = 0
        self._started = perf_counter()
        self.done = False

    @staticmethod
    def _external(point):
        raise RuntimeError("Supply the objective value with tell()")

    @property
    def trials(self):
        """Independent snapshots in trial ID order."""
        return tuple(deepcopy(t) for t in self._trials.values())

    def ask(self, n=1):
        """Issue up to n unassigned points, never crossing a generation boundary."""
        if type(n) is not int or n < 1:
            raise ValueError("n must be a positive integer")
        if self.done:
            return []
        start = len(self._trials)
        issued = []
        for i in range(start, min(start + n, self._offset + len(self._points))):
            params = self.space.map_to_original_space(self._points[i - self._offset])
            trial = Trial(i, params, int(self._seeds.integers(2**32)))
            self._trials[i] = trial
            issued.append(deepcopy(trial))
        return issued

    def tell(
        self,
        trial_id,
        value=None,
        *,
        status="completed",
        error=None,
        started_at=None,
        duration=None,
    ):
        """Resolve an issued ID once. Duplicate deliveries return False."""
        if type(trial_id) is not int or trial_id not in self._trials:
            raise KeyError(trial_id)
        trial = self._trials[trial_id]
        if trial.status != "pending":
            return False
        if status not in ("completed", "failed", "cancelled", "timeout"):
            raise ValueError("Invalid trial status")
        if status == "completed":
            if isinstance(value, (int, np.integer)):
                value = int(value)
            else:
                value = float(value)
                if not np.isfinite(value):
                    status, value, error = "failed", None, "non-finite objective"
        elif value is not None:
            raise ValueError("Only completed trials can have a value")
        self._trials[trial_id] = replace(
            trial,
            value=value,
            status=status,
            error=error,
            started_at=started_at,
            duration=duration,
        )
        self._received += 1
        if self._received == len(self._points):
            self._advance()
        return True

    def _advance(self):
        solver = self._solver
        batch = [self._trials[i] for i in range(self._offset, len(self._trials))]
        scores = [t.value if t.value is not None else np.inf for t in batch]
        failed = sum(t.value is None for t in batch)
        solver.n_evals += len(batch)
        solver.n_attempts += len(batch)
        solver.n_failures += failed
        if any(isinstance(v, int) and abs(v) > 2**53 for v in scores):
            solver._score_dtype = object
        initial = self._generation == 0
        if initial and failed == len(batch):
            self.done = True
        else:
            solver._finish_batch(self._points, scores, failed, initial)
            self.done = self._generation >= solver._run_epochs
            if not initial:
                epoch = self._generation - 1
                solver.history.update_history(epoch, perf_counter() - self._started)
                if solver.verbose:
                    print(f"Epoch: {epoch}, Best Score: {solver.get_best_score()}")
                self.done |= solver.history.is_early_stopping(
                    epoch, solver.early_stopping
                )
        if self.done:
            solver.history.trim()
            return
        self._generation += 1
        self._offset = len(self._trials)
        self._received = 0
        self._started = perf_counter()
        self._points = solver._propose()

    @property
    def result(self):
        if not self.done:
            raise RuntimeError("Search is not finished")
        solver = self._solver
        if solver.get_best_score() is None:
            raise ValueError("No finite objective value in the initial population")
        params = self.space.map_to_original_space(solver.get_best_solution())
        return SearchResult(
            params, solver.get_best_score(), solver.n_evals, solver.n_failures
        )

    async def run_async(
        self, objective, *, n_workers=4, timeout=None, pass_trial=False
    ):
        """Evaluate an async objective with bounded concurrency."""
        from .execution import run_async

        return await run_async(self, objective, n_workers, timeout, pass_trial)

    def run(
        self,
        objective,
        *,
        backend="serial",
        n_workers=1,
        timeout=None,
        pass_trial=False,
    ):
        """Evaluate locally. The serial backend propagates objective exceptions."""
        from .execution import run_processes, validate

        validate(objective, n_workers, timeout)
        if backend == "process":
            return run_processes(self, objective, n_workers, timeout, pass_trial)
        if backend != "serial" or timeout is not None:
            raise ValueError(
                "Choose serial or process. Timeouts require process or run_async."
            )
        while not self.done:
            batch = self.ask(1)
            if not batch:
                raise RuntimeError("Waiting for pending trials")
            trial = batch[0]
            start = perf_counter()
            try:
                value = objective(trial if pass_trial else trial.params)
                self.tell(
                    trial.id, value, started_at=start, duration=perf_counter() - start
                )
            except Exception as exc:
                self.tell(
                    trial.id,
                    status="failed",
                    error=type(exc).__name__,
                    started_at=start,
                    duration=perf_counter() - start,
                )
                raise
        return self.result


def minimize(
    objective: Callable,
    space: dict | Space,
    *,
    method="iwpso",
    max_evals=100,
    seed=None,
    backend="serial",
    n_workers=1,
    timeout=None,
    pass_trial=False,
    **options,
) -> SearchResult:
    """Minimize a scalar function of a parameter dictionary under a call budget."""
    return Study(space, method=method, max_evals=max_evals, seed=seed, **options).run(
        objective,
        backend=backend,
        n_workers=n_workers,
        timeout=timeout,
        pass_trial=pass_trial,
    )


async def minimize_async(
    objective, space, *, n_workers=4, timeout=None, pass_trial=False, **options
):
    """Minimize an awaitable objective using a bounded queue of replies."""
    return await Study(space, **options).run_async(
        objective, n_workers=n_workers, timeout=timeout, pass_trial=pass_trial
    )
