"""Function search and the shared adapter from named spaces to optimizers."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction
from math import isfinite, ulp
from time import perf_counter

import numpy as np

from hyponic.finite import Domain
from hyponic.journal import Measurement, encode, units
from hyponic.optimizers.discrete import DiscreteGA, Local, Memetic, RankGA
from hyponic.optimizers.genetic_based.GA import GA
from hyponic.optimizers.random_search import Random
from hyponic.optimizers.swarm_based.PSO import IWPSO, PSO
from hyponic.space import Space


def _readings(values):
    """Preserve integers and reject ambiguous or lossy telemetry."""
    if not isinstance(values, (tuple, list, np.ndarray)):
        raise ValueError("Expected a sequence of numeric readings")
    result = []
    for x in values:
        if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
            result.append(int(x))
        elif isinstance(x, (float, np.floating)) and isfinite(x) and float(x) == x:
            result.append(float(x))
        else:
            raise ValueError("Expected finite integer or floating-point readings")
    return tuple(result)


def _excess(value, limit, scale):
    # Compare before division. Rounding a positive excess to zero would make
    # an ineligible point selectable and cache that mistake across searches.
    if value <= limit:
        return 0.0
    delta = (Fraction(value) - Fraction(limit)) / Fraction(scale)
    return max(ulp(0.0), float(delta))


@dataclass(frozen=True)
class SearchResult:
    best_params: dict | None
    best_value: int | float | None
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
    cost: int | None = None
    reserved: int = 0
    repeat: bool = False
    evaluated: bool | None = None
    source: str = "optimizer"
    parents: tuple[int, ...] = ()
    constraints: tuple[int | float, ...] = ()
    violation: float | None = None

    @property
    def feasible(self):
        return self.value is not None and not self.violation

    @property
    def rank(self):
        if self.value is None:
            return (2, 0)
        if self.violation:
            return (1, self.violation)
        return (0, self.value)

    @property
    def feedback(self):
        if self.value is None:
            return np.inf
        if not self.constraints:
            return self.value
        # A fixed monotone mapping keeps feasible scores below all violations
        # for optimizers that retain numerical scores across generations.
        if self.violation:
            return self.violation
        x = self.value
        return -1 / (1 + x) if x >= 0 else -2 + 1 / (1 - x)


_METHODS = {
    "iwpso": IWPSO,
    "pso": PSO,
    "ga": GA,
    "random": Random,
    "local": Local,
    "discrete_ga": DiscreteGA,
    "memetic": Memetic,
    "rank_ga": RankGA,
}


class Study:
    """Coordinate a single minimization. Only the coordinator calls ask and tell."""

    def __init__(
        self,
        space,
        *,
        method="iwpso",
        max_evals=100,
        seed=None,
        journal=None,
        unique=None,
        initial=(),
        forbidden=(),
        limits=(),
        scales=None,
        **options,
    ):
        if isinstance(method, str):
            method = _METHODS.get(method.lower())
        if method not in _METHODS.values():
            raise ValueError(f"Unknown method. Choose from {', '.join(_METHODS)}")
        if max_evals is None:
            raise ValueError("max_evals must be a positive integer")
        if options.get("minmax") not in (None, "min"):
            raise ValueError("minimize requires minmax='min'")
        self._space = deepcopy(space if isinstance(space, Space) else Space(space))
        options.setdefault("epoch", int(max_evals))
        self._discrete = issubclass(method, Local)
        if unique is None:
            unique = self._discrete
        if type(unique) is not bool:
            raise TypeError("unique must be a boolean")
        self.unique = unique
        self._initial = deepcopy(tuple(initial))
        self._forbidden = deepcopy(tuple(forbidden))
        if method is Random and unique and options.get("replace"):
            raise ValueError("replace=True conflicts with unique=True")
        # Random still samples without replacement when unique mode is off.
        # Its original permutation cannot account for substituted points.
        self._avoid_seen = unique or (
            method is Random
            and bool(self._initial or self._forbidden)
            and not options.get("replace", False)
        )
        self.limits = _readings(limits)
        self.scales = (1.0,) * len(self.limits) if scales is None else _readings(scales)
        if len(self.limits) != len(self.scales) or not all(v > 0 for v in self.scales):
            raise ValueError(
                "Expected finite limits and one positive scale per constraint"
            )
        self.journal = journal
        if journal is not None:
            config = options.copy()
            if unique or self._initial:
                config.update(unique=unique, initial=self._initial)
            if self._forbidden:
                config.update(forbidden=self._forbidden)
            if self.limits:
                config.update(limits=self.limits, scales=self.scales)
            seed = journal.bind(self._space, method, max_evals, seed, config)
        if self._avoid_seen and method is Random:
            # Domain owns the remaining slots, including explicit repeats.
            options["replace"] = True
        self._solver = method(seed=seed, max_evals=max_evals, **options)
        self._initialize()
        if journal is not None:
            self._restore()

    def _initialize(self):
        low, high = self._space.bounds
        self._domain = (
            Domain(self._space, self._solver.seed)
            if self.unique or self._initial or self._discrete or self._forbidden
            else None
        )
        if self._domain:
            self._domain.forbidden = {self._domain.point(p) for p in self._forbidden}
            for params in self._initial:
                self._domain.point(params)
        # The optimizer only proposes and accepts batches here. It never calls a worker.
        self._points = self._solver._start(
            {
                "fit_func": self._external,
                "lb": low,
                "ub": high,
                "minmax": "min",
                "space": self._space,
                "domain": self._domain,
            }
        )
        if self._discrete:
            self._solver.unique = self.unique
        self._seeds = np.random.default_rng(
            np.random.SeedSequence(self._solver.seed).spawn(1)[0]
        )
        self._trials = {}
        self._offset = self._received = self._generation = 0
        self._started = perf_counter()
        self.done = False
        self._unknown = set()
        if self._domain and self.excluded == self._domain.size:
            self.done = True
            return
        self._prepare()

    @property
    def excluded(self):
        return len(self._domain.forbidden) if self._domain else 0

    @property
    def rejected_children(self):
        """Genetic draws rejected before evaluation, including pending batches."""
        return getattr(self._solver, "rejected_children", 0)

    def _prepare(self):
        if self._domain:
            self._population = self._points
            self._points, self._sources = self._domain.prepare(
                self._points,
                self._initial[self._offset : self._offset + len(self._points)],
                self._avoid_seen,
            )

    def _repeat_slot(self, index, point):
        # A retry displaces an unused proposal. An apparently final short
        # batch must still issue it if both the budget and population allow.
        size = len(self._points)
        if size < self._solver._batch_size():
            if size == len(self._population):
                # Categorical policies can return fewer rows than requested.
                self._population = np.vstack((self._points, self._points[index]))
                self._solver.coords = self._population
            self._points = self._population[: size + 1]
            self._points[size] = self._points[index]
            self._sources.append(self._sources[index])
            if self._discrete:
                self._solver.origins.append(self._solver.origins[index])
        self._points[index] = point

    def _ensure_batch(self):
        if self._points is None:
            self._points = self._solver._propose()
            self._prepare()

    def _params(self, i, repeat):
        if self.unique and repeat and i:
            return deepcopy(self._trials[i - 1].params)
        return self._space.map_to_original_space(self._points[i - self._offset])

    def _restore(self):
        # Reconstruct the RNG, population and history from ordered replies.
        # Replaying never calls the objective or consults the current cache.
        for i, generation, params, seed, repeat, fields in self.journal.restore():
            if self.done or generation != self._generation or i != len(self._trials):
                raise ValueError("Incompatible journal generation")
            trial = self._candidate(i, repeat)
            if trial.seed != seed or encode(trial.params) != params:
                raise ValueError("Replayed trial differs from journal")
            if "constraints" in fields:
                fields["constraints"] = tuple(fields["constraints"])
            if "parents" in fields:
                fields["parents"] = tuple(fields["parents"])
            self._apply(replace(trial, **fields))
        self._started = perf_counter()
        stop = self.journal.cost_stop()
        if stop is not None:
            if (
                self.done
                or stop != (self._generation, self._received)
                or self._received != len(self._trials) - self._offset
            ):
                raise ValueError("Incompatible journal stop boundary")
            self._stop_for_cost(replay=True)

    @property
    def unresolved(self):
        return tuple(deepcopy(self._trials[i]) for i in sorted(self._unknown))

    def reconcile(self, lookup):
        """Query the executor by trial ID. None leaves the reservation open."""
        for trial in self.unresolved:
            reply = lookup(trial)
            if reply is not None:
                self.tell(trial.id, reply)
        return self.unresolved

    @staticmethod
    def _external(point):
        raise RuntimeError("Supply the objective value with tell()")

    @property
    def space(self):
        """Return a snapshot so callers cannot change the coordinates of a run."""
        return deepcopy(self._space)

    @property
    def trials(self):
        """Independent snapshots in trial ID order."""
        return tuple(deepcopy(t) for t in self._trials.values())

    def _candidate(self, i, repeat, params=None):
        if params is None:
            self._ensure_batch()
            params = self._params(i, repeat)
        source = "optimizer"
        parents = ()
        if self._domain:
            index = i - self._offset
            point = self._domain.point(params)
            source = self._sources[index]
            if self.unique and repeat and i:
                self._repeat_slot(index, point)
                source = "repeat"
            if self._discrete and source == "optimizer":
                source, parents = self._solver.origins[index]
            self._domain.seen.add(point)
        return Trial(
            i,
            params,
            int(self._seeds.integers(2**32)),
            repeat=repeat,
            source=source,
            parents=parents,
        )

    def _stop_for_cost(self, *, replay=False):
        count = len(self._trials) - self._offset
        if self._received != count:
            return
        if not replay:
            self.journal.record_stop(self._generation, count)
        if count:
            # Commit a partial final generation only after every reply arrives.
            self._points = self._points[:count]
            self._solver._run_epochs = self._generation
            self._advance()
        else:
            self.done = True
            self._solver.history.trim()

    def ask(self, n=1, *, repeat=False):
        """Issue up to n points. repeat=True requests fresh, uncached measurements."""
        if type(n) is not int or n < 1:
            raise ValueError("n must be a positive integer")
        if type(repeat) is not bool:
            raise TypeError("repeat must be a boolean")
        if self.journal is None or self.done or self._unknown:
            return self._issue(n, repeat)

        before = len(self._trials)
        try:
            with self.journal.issuing():
                return self._issue(n, repeat)
        except BaseException:
            # Cache hits can advance entire generations. Rebuild only on error,
            # retaining pending tasks already handed to the live executor.
            trials = self._trials
            self._initialize()
            for i in range(before):
                self._candidate(i, trials[i].repeat)
                self._apply(trials[i])
            raise

    def _issue(self, n, repeat):
        issued = []
        while not self.done and not self._unknown and len(issued) < n:
            i = len(self._trials)
            self._ensure_batch()
            if i == self._offset + len(self._points):
                break
            params = self._params(i, repeat)
            if self.journal is not None:
                action, key, value = self.journal.plan(params, repeat)
                if action == "wait":
                    break
                if action == "stop":
                    self._stop_for_cost()
                    break
            trial = self._candidate(i, repeat, params)
            if self.journal is not None:
                if action == "cached":
                    trial = replace(
                        trial,
                        status="cached",
                        value=value["value"],
                        constraints=tuple(value.get("constraints", ())),
                        violation=value.get("violation"),
                        cost=0,
                        duration=0.0,
                        evaluated=False,
                    )
                else:
                    trial = replace(trial, reserved=self.journal.reservation)
                self.journal.reserve(trial, self._generation, key)
            self._apply(trial)
            if trial.status == "pending":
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
        cost=None,
        evaluated=None,
        constraints=(),
    ):
        """Resolve an issued ID once. Duplicate deliveries return False."""
        if type(trial_id) is not int or trial_id not in self._trials:
            raise KeyError(trial_id)
        trial = self._trials[trial_id]
        if trial.status not in ("pending", "unknown"):
            return False
        if status not in ("completed", "failed", "cancelled", "timeout", "unknown"):
            raise ValueError("Invalid trial status")
        if isinstance(value, Measurement):
            if cost is not None:
                raise ValueError("Cost supplied twice")
            if len(constraints):
                raise ValueError("Constraints supplied twice")
            constraints = value.constraints
            value, cost = value.value, value.cost
        if cost is not None:
            cost = units(cost)
        if self.journal is not None and cost is None:
            # A missing response cannot confirm a zero charge, even without
            # a spending limit. Only the executor can confirm a free failure.
            if status != "completed":
                status = "unknown"
            elif self.journal.priced:
                raise ValueError("Supply the confirmed cost or return Measurement")
        if status == "unknown":
            if trial.status == "unknown":
                return False
            if cost is not None:
                raise ValueError("An unknown outcome cannot confirm a cost")
        violation = None
        raw = ()
        if status == "completed" and self.limits:
            try:
                raw = _readings(constraints)
                violation = sum(
                    _excess(x, limit, scale)
                    for x, limit, scale in zip(
                        raw, self.limits, self.scales, strict=True
                    )
                )
                if not isfinite(violation):
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                status, value, error = (
                    "failed",
                    None,
                    "missing or invalid constraint measurement",
                )
                raw, violation = (), None
        elif status == "completed" and len(constraints):
            raise ValueError("Declare limits before providing constraints")
        if status == "completed":
            if isinstance(value, (int, np.integer)):
                value = int(value)
            else:
                value = float(value)
                if not np.isfinite(value):
                    status, value, error = "failed", None, "non-finite objective"
        elif value is not None:
            raise ValueError("Only completed trials can have a value")
        start = started_at if started_at is not None else trial.started_at
        if evaluated is not None and type(evaluated) is not bool:
            raise TypeError("evaluated must be a boolean or None")
        if status == "unknown":
            evaluated = None
        elif evaluated is None:
            evaluated = status != "cancelled" or start is not None or bool(cost)
        elif not evaluated and (status == "completed" or cost or start is not None):
            raise ValueError(
                "A completed, charged or started trial counts as evaluated"
            )
        settled = replace(
            trial,
            evaluated=evaluated,
            constraints=raw,
            violation=violation if status == "completed" else None,
            value=value,
            status=status,
            error=error,
            started_at=start,
            duration=duration if duration is not None else trial.duration,
            cost=cost if status == "unknown" else (cost or 0),
            reserved=trial.reserved if status == "unknown" else 0,
        )
        if self.journal is not None:
            self.journal.settle(trial, settled)
        self._apply(settled)
        return True

    def _apply(self, trial):
        self._trials[trial.id] = trial
        if trial.status == "unknown":
            self._unknown.add(trial.id)
            return
        if trial.status == "pending":
            return
        self._unknown.discard(trial.id)
        self._received += 1
        if self._received == len(self._points):
            self._advance()

    def _advance(self):
        solver = self._solver
        batch = [self._trials[i] for i in range(self._offset, len(self._trials))]
        scores = [t.feedback for t in batch]
        failed = sum(t.value is None for t in batch)
        # The optimizer advances by proposal slots, even for cached or unsent points.
        solver.n_evals += len(batch)
        solver.n_attempts += len(batch)
        solver.n_failures += failed
        if any(isinstance(v, int) and abs(v) > 2**53 for v in scores):
            solver._score_dtype = object
        initial = self._generation == 0
        if self._discrete:
            solver.observe(batch)
        if initial and failed == len(batch):
            self.done = not self._discrete or not solver._run_epochs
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
        if (
            self._avoid_seen
            and len(self._domain.seen) + self.excluded == self._domain.size
        ):
            self.done = True
        if self.done:
            solver.history.trim()
            return
        self._generation += 1
        self._offset = len(self._trials)
        self._received = 0
        self._started = perf_counter()
        # Charge constructing the next population to the ask that needs it.
        self._points = None

    @property
    def result(self):
        if not self.done:
            raise RuntimeError("Search is not finished")
        solver = self._solver
        if self.limits or self._discrete or self._forbidden:
            best = min(
                (t for t in self._trials.values() if t.feasible),
                key=lambda t: (t.value, t.id),
                default=None,
            )
            params, value = (
                (deepcopy(best.params), best.value) if best else (None, None)
            )
        else:
            if solver.get_best_score() is None:
                raise ValueError("No finite objective value in the initial population")
            params = self._space.map_to_original_space(solver.get_best_solution())
            value = solver.get_best_score()
        # Journals written before the evaluated flag counted every non-cache slot.
        calls = failures = 0
        for trial in self._trials.values():
            if trial.evaluated is not False and trial.status != "cached":
                calls += 1
                failures += trial.status != "completed"
        return SearchResult(params, value, calls, failures)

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
                if self.done:
                    break
                raise RuntimeError(
                    "Waiting for pending trials. Reconcile unresolved IDs"
                )
            trial = batch[0]
            start = perf_counter()
            try:
                value = objective(trial if pass_trial else trial.params)
                self.tell(
                    trial.id, value, started_at=start, duration=perf_counter() - start
                )
            except (Exception, KeyboardInterrupt) as exc:
                self.tell(
                    trial.id,
                    status="unknown" if self.journal is not None else "failed",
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
