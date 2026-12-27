# Deterministic step checks for the five individual-update solvers.

import numpy as np
import pytest

import hyponic as hp

pytestmark = pytest.mark.unit


def problem(fn, direction="min", dimensions=1):
    return dict(
        lb=[-1.0] * dimensions, ub=[1.0] * dimensions, minmax=direction, fit_func=fn
    )


@pytest.mark.parametrize("direction,sign", [("min", 1), ("max", -1)])
def test_annealing_accepts_against_current_score_and_preserves_record(direction, sign):
    from math import exp
    from unittest.mock import Mock

    solver = hp.SA(population_size=1, epoch=50, seed=5, max_evals=3)
    scores = iter([0, sign, 2 * sign])
    solver.initialize(problem(lambda x: next(scores), direction))
    original = solver.get_best_solution()
    solver.rng = Mock()
    solver.rng.uniform.return_value = np.array([[0.05]])
    solver.rng.random.side_effect = [np.nextafter(exp(-1), 0), 0.1]
    solver.evolve(0)
    assert solver.get_current_best_score() == sign
    assert solver.get_best_score() == 0
    np.testing.assert_array_equal(solver.get_best_solution(), original)
    solver.evolve(1)
    assert solver.get_current_best_score() == sign
    solver.rng.random.side_effect = None
    solver.rng.random.return_value = exp(-1)
    assert not solver._accept_move(sign, 0, 1.0)
    assert solver._accept_move(-sign, 0, 0.01)
    assert solver._accept_move(0, 0, 0.01)
    assert not solver._accept_move(sign * np.inf, sign * np.inf, 1)


def test_annealing_huge_integer_gap_does_not_overflow():
    values = iter([10**500, 10**501, 10**500 - 1])
    solver = hp.SA(epoch=2, population_size=1, seed=0)
    with np.errstate(all="raise"):
        _, score = solver.solve(problem(lambda x: next(values)))
    assert score == 10**500 - 1
    assert solver.get_history()["global_best_fitness_list"].tolist() == [10**500, score]


@pytest.mark.parametrize("direction,sign", [("min", 1), ("max", -1)])
def test_bee_ranks_handle_ties_signed_and_invalid_scores(direction, sign):
    scores = iter([-3 * sign, 0, 0, 7 * sign, np.nan])
    solver = hp.ABC(population_size=5, seed=1)
    solver.initialize(problem(lambda x: next(scores), direction))
    np.testing.assert_array_equal(solver._preference_weights(), [3, 2, 2, 1, 0])
    for i in range(5):
        assert solver._neighbor(i) != i
    solver.fitness[:] = sign * np.inf
    np.testing.assert_array_equal(solver._preference_weights(), np.ones(5))


def test_bee_visits_one_free_axis_and_scout_uses_exact_limit():
    points = []
    solver = hp.ABC(epoch=1, population_size=1, limits=2, seed=10)
    spec = problem(lambda x: points.append(x.copy()) or 1, dimensions=3)
    spec["lb"][0] = 1
    solver.solve(spec)
    assert len(points) == 4 and solver.trials[0] == 0
    assert all(x[0] == 1 for x in points)
    assert all(np.count_nonzero(row != points[0]) == 1 for row in points[1:3])
    np.testing.assert_array_equal(solver.get_current_best_solution(), points[-1])
    np.testing.assert_array_equal(solver.get_best_solution(), points[0])


def test_bee_budget_stops_between_scout_replacements():
    solver = hp.ABC(epoch=2, population_size=3, limits=1, max_evals=10, seed=11)
    solver.solve(problem(lambda x: 0))
    assert solver.n_evals == 10 and solver.history.epoch == 1
    assert solver.trials[0] == 0 and all(solver.trials[1:] > 0)
    solver.limits = True
    with pytest.raises(ValueError, match="limits"):
        solver.solve(problem(lambda x: 0))
    assert solver.trials is None and solver.n_evals == 0


@pytest.mark.parametrize("size", [1, 3])
def test_ants_can_leave_initial_support_in_one_dimension(size):
    log = []
    solver = hp.ACO(epoch=8, population_size=size, seed=0, q=0, rho=1, beta=1e6)
    with np.errstate(all="raise"):
        solver.solve(problem(lambda x: log.append(x[0]) or x[0] ** 2))
    assert len(set(log)) > size and all(-1 <= v <= 1 for v in log)
    assert solver.get_best_score() == min(v**2 for v in log)


def test_partial_ant_step_carries_the_selected_source_trail(monkeypatch):
    solver = hp.ACO(epoch=2, population_size=3, seed=0, max_evals=4, q=2, rho=0.5)
    scores = iter([10, 20, 30, 5])
    solver.initialize(problem(lambda x: next(scores)))
    old = solver.pheromone.copy()
    monkeypatch.setattr(solver, "_sample", lambda n: (np.array([[0.7]]), old[[2]]))
    solver.evolve(0)
    assert list(solver.fitness) == [5, 10, 20]
    np.testing.assert_allclose(
        solver.pheromone[:, 0], old[[2, 0, 1], 0] / 2 + np.array([1, 2 / 3, 1 / 3])
    )
    assert solver.get_best_solution()[0] == 0.7


def test_ant_weight_extremes_and_invalid_sources():
    solver = hp.ACO(seed=1, alpha=1e308, beta=1e308)
    with np.errstate(all="raise"):
        probs = solver._probabilities(
            np.array([1e300, 0.0, 1.0]), np.array([1.0, 2.0, 0.0])
        )
    np.testing.assert_equal(probs, [1.0, 0.0, 0.0])
    for name in ("alpha", "beta", "rho", "q"):
        with pytest.raises(ValueError, match=name):
            hp.ACO(**{name: np.nan}).solve(problem(lambda x: pytest.fail("called")))


@pytest.mark.parametrize("direction,sign", [("min", 1), ("max", -1)])
def test_wolves_use_three_ranked_leaders_and_one_snapshot(direction, sign):
    from unittest.mock import Mock

    solver = hp.GWO(epoch=2, population_size=4, seed=10)
    calls = iter([3 * sign, 1 * sign, 4 * sign, 2 * sign])
    solver.initialize(problem(lambda x: next(calls, 9 * sign), direction))
    solver.coords[:, 0] = [0.2, 0.5, -1, 0.8]
    np.testing.assert_array_equal(solver._leaders()[:, 0], [0.5, 0.8, 0.2])
    solver.rng = Mock()
    # a=2, C=1 and A=1 for all three leaders.
    solver.rng.random.side_effect = [np.full((3, 4, 1), 0.75), np.full((3, 4, 1), 0.5)]
    solver.evolve(0)
    expected = [
        np.mean([leader - abs(leader - x) for leader in (0.5, 0.8, 0.2)])
        for x in (0.2, 0.5, -1, 0.8)
    ]
    np.testing.assert_allclose(solver.coords[:, 0], expected)
    assert (
        solver.get_current_best_score() == 9 * sign and solver.get_best_score() == sign
    )


def test_wolves_ignore_failed_leaders_and_leave_the_tail_unchanged():
    solver = hp.GWO(epoch=3, population_size=3, max_evals=7, seed=5)
    scores = iter([np.nan, 1, np.nan, np.inf, np.inf, np.inf, 0])
    solver.initialize(problem(lambda x: next(scores)))
    best = solver.get_best_solution()
    np.testing.assert_array_equal(solver._leaders(), [best])
    solver.evolve(0)
    assert solver.get_current_best_score() is None
    np.testing.assert_array_equal(solver._leaders(), [best])
    snapshot = solver.coords.copy()
    solver.evolve(1)
    np.testing.assert_array_equal(solver.coords[1:], snapshot[1:])
    assert solver.n_evals == 7 and solver.n_failures == 5


def test_large_finite_wolf_bounds_do_not_overflow():
    solver = hp.GWO(epoch=3, population_size=2, seed=1)

    def objective(x):
        assert np.isfinite(x[0]) and 1e308 <= x[0] <= 1.5e308
        return x[0]

    with np.errstate(over="raise", invalid="raise"):
        solver.solve(dict(fit_func=objective, lb=[1e308], ub=[1.5e308], minmax="min"))


def test_cuckoo_flight_scale_and_record_nest():
    from unittest.mock import Mock

    solver = hp.CS(population_size=1, seed=2, alpha=0.5, k=2)
    solver.initialize(problem(lambda x: x[0]))
    solver.best_solution[:] = 0
    solver.rng = Mock()
    solver.rng.normal.side_effect = [np.array([1.0]), np.array([1.0])] * 2
    for start, width in [(0.5, 0.5), (0.0, 0.2)]:
        flight = solver._levy_flight(np.array([start]))
        assert flight[0] == pytest.approx(start + width * 0.6965745025576968)


@pytest.mark.parametrize("direction,sign", [("min", 1), ("max", -1)])
def test_cuckoo_replaces_worst_first_with_one_call_left(direction, sign):
    scores = iter([3 * sign, sign, 2 * sign, 9 * sign, 8 * sign])
    solver = hp.CS(population_size=3, pa=1, max_evals=5, seed=7)
    _, best = solver.solve(problem(lambda x: next(scores), direction))
    assert solver.n_evals == 5 and best == sign
    assert list(solver.fitness) == [8 * sign, sign, 2 * sign]


def test_single_nest_can_be_discovered_or_explore_alone():
    for pa in (0, 0.25, 1):
        trace = []
        solver = hp.CS(epoch=30, population_size=1, pa=pa, seed=3)
        solver.solve(problem(lambda x: trace.append(x[0]) or len(trace)))
        assert trace[0] != trace[1]
        assert solver.get_best_score() == 1
        if pa == 0:
            assert len(trace) == 31
        elif pa == 1:
            assert len(trace) == 61 and solver.get_current_best_score() == 61
        else:
            assert 31 < len(trace) < 61


def test_invalid_cuckoo_options_fail_before_evaluation():
    for options in (
        dict(pa=1.1),
        dict(pa=np.nan),
        dict(alpha=-1),
        dict(k=np.inf),
        dict(k=1e300, alpha=1e300),
    ):
        with pytest.raises(ValueError):
            hp.CS(**options).solve(problem(lambda x: pytest.fail("called")))


@pytest.mark.parametrize("direction,sign", [("min", 1), ("max", -1)])
def test_annealing_mixed_gap_changes_the_selected_point(direction, sign):
    from math import exp
    from unittest.mock import Mock

    def objective(x):
        if x[0] < -0.5:
            return sign * (2**53 + 1)
        if x[0] < -0.478:
            return sign * (2**53 - 1)
        return sign * float(2**53)

    solver = hp.SA(epoch=2, population_size=1, seed=2)
    point, value = solver.solve(problem(objective, direction))
    assert value == sign * (2**53 - 1)
    assert point[0] == pytest.approx(-0.4784080677328268)

    solver.rng = Mock()
    for previous, score, gap in [
        (float(2**53), 2**53 + 1, 1),
        (2**53 + 1, float(2**53 + 2), 1),
        (1, 1.25, 0.25),
        (1.75, 2, 0.25),
    ]:
        solver.rng.random.return_value = exp(-gap)
        assert not solver._accept_move(sign * score, sign * previous, 1)
        solver.rng.random.return_value = np.nextafter(exp(-gap), 0)
        assert solver._accept_move(sign * score, sign * previous, 1)
    assert not solver._accept_move(sign * 10**500, sign * 0.5, 1)


def test_ant_common_factors_cancel_before_exponentiation():
    with np.errstate(all="raise"):
        for trail, rank, alpha, beta in [
            ([0.5, 0.5], [1.0, 2.0], 1e308, 1),
            ([1.0, 2.0], [2.0, 2.0], 1, 1e308),
            ([0.0, 0.0], [1.0, 2.0], 1e308, 1),
        ]:
            solver = hp.ACO(alpha=alpha, beta=beta)
            p = solver._probabilities(np.array(trail + [3.0]), np.array(rank + [0.0]))
            np.testing.assert_allclose(p, [1 / 3, 2 / 3, 0])
        peak = 1e300
        p = hp.ACO(alpha=1e18)._probabilities(
            np.array([np.nextafter(peak, 0), peak]), np.ones(2)
        )
        assert p[0] < 1e-40 and p[1] == 1.0


def test_constant_ant_trails_make_trajectory_independent_of_alpha():
    def trace(alpha):
        log = []
        solver = hp.ACO(population_size=2, epoch=4, q=0, rho=0.5, alpha=alpha, seed=17)
        solver.solve(problem(lambda x: log.append(x[0]) or x[0] ** 2))
        return log

    np.testing.assert_array_equal(trace(0.0), trace(1e18))


def test_cuckoo_flight_respects_rescaling_before_clipping():
    def trace(scale):
        points = []
        s = hp.CS(epoch=1, population_size=2, seed=14, pa=0, alpha=0.01)
        _, score = s.solve(
            dict(
                lb=[0.0],
                ub=[1.6 * scale],
                minmax="min",
                fit_func=lambda x: points.append(x[0] / scale) or x[0],
            )
        )
        return points, score / scale

    ref, best = trace(1.0)
    with np.errstate(all="raise"):
        points, score = trace(1e308)
    np.testing.assert_allclose(points, ref, rtol=1e-14)
    assert score == pytest.approx(best) and score > 0


def test_cuckoo_extreme_products_keep_sign_and_zero():
    from unittest.mock import Mock

    for alpha, k, best, expected in [
        (1e-200, 1e-200, -8e307, 8e-93),
        (1e300, 1.0, -1e-320, 1e-320 * 1e300),
        (1e308, 1.0, -8e307, 8e307),
        (0.0, 1.0, -8e307, 0.0),
    ]:
        for sign in (-1, 1):
            solver = hp.CS(population_size=1, seed=0, alpha=alpha, k=k)
            solver.initialize(
                dict(lb=[-8e307], ub=[8e307], minmax="min", fit_func=lambda x: x[0])
            )
            solver.best_solution[:] = best
            solver.rng = Mock()
            solver.rng.normal.side_effect = [
                np.array([sign / 0.6965745025576968]),
                np.array([1.0]),
            ]
            with np.errstate(all="raise"):
                actual = solver._levy_flight(np.zeros(1))[0]
            assert actual == pytest.approx(sign * expected, rel=1e-12, abs=0)


def test_wolves_last_coefficient_uses_the_reachable_epoch_count():
    from unittest.mock import Mock

    for limit in (4, 5, 6, 7, 9):
        solver = hp.GWO(population_size=3, epoch=50, seed=10, max_evals=limit)
        solver.initialize(problem(lambda x: 0))
        epochs = (limit - 1) // 3
        for epoch in range(epochs - 1):
            solver.evolve(epoch)
        solver.coords[:, 0] = [0.0, 0.3, 0.6]
        solver.rng = Mock()
        draws = iter([0.75, 0.5])
        solver.rng.random.side_effect = lambda shape: np.full(shape, next(draws))
        # C=1, A=a/2=1/T. The first wolf has mean distance 0.3.
        points = solver._propose(epochs - 1)
        assert points[0, 0] == pytest.approx(0.3 - 0.3 / epochs, abs=1e-14)
        assert len(points) == limit - 3 * epochs
        if len(points) > 1:
            assert points[1, 0] == pytest.approx(0.3 - 0.2 / epochs)


def test_wolves_do_not_force_a_duplicate_final_batch():
    for limit in (120, 121, 132):
        trace = []
        solver = hp.GWO(population_size=12, epoch=121, seed=100, max_evals=limit)
        solver.solve(problem(lambda x: trace.append(tuple(x)) or x @ x, dimensions=5))
        assert len(trace) == solver.n_evals == limit
        final_size = (limit - 1) % 12 + 1
        assert len(set(trace[-final_size:])) == final_size
