"""Function search and the shared adapter from named spaces to optimizers."""

from dataclasses import dataclass
from typing import Callable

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
        dict(fit_func=evaluate, lb=low, ub=high, minmax=direction, space=space),
        verbose=verbose,
    )
    return space.map_to_original_space(point), value


def minimize(
    objective: Callable,
    space: dict | Space,
    *,
    method="iwpso",
    max_evals=100,
    seed=None,
    **options,
) -> SearchResult:
    """Minimize a scalar function of a parameter dictionary under a call budget."""
    methods = {"iwpso": IWPSO, "pso": PSO, "ga": GA, "random": Random}
    if isinstance(method, str):
        method = methods.get(method.lower())
    if method not in methods.values():
        raise ValueError(f"Unknown method. Choose from {', '.join(methods)}")
    if not callable(objective):
        raise TypeError("objective must be callable")
    if max_evals is None:
        raise ValueError("max_evals must be a positive integer")
    if options.get("minmax") not in (None, "min"):
        raise ValueError("minimize requires minmax='min'")
    if not isinstance(space, Space):
        space = Space(space)
    # The budget sets the default stopping point even for small populations.
    options.setdefault("epoch", int(max_evals))
    solver = method(seed=seed, max_evals=max_evals, **options)
    params, value = solve_space(solver, space, objective, "min")
    return SearchResult(params, value, solver.n_evals, solver.n_failures)
