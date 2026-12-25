"""Compare optimizer results with the actual evaluations, including initialization."""

import numpy as np
import pytest

from hyponic import GA, IWPSO, PSO


class RecordedObjective:
    def __init__(self, function):
        self.function = function
        self.points = []
        self.scores = []

    def __call__(self, point):
        self.points.append(point.copy())
        score = float(self.function(point))
        self.scores.append(score)
        return score

    def problem(self, direction, low=(-2.0, 0.0), high=(1.0, 3.0)):
        return {"fit_func": self, "lb": low, "ub": high, "minmax": direction}


@pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA])
@pytest.mark.parametrize("direction", ["min", "max"])
def test_constant_objective_stays_within_bounds(algorithm, direction):
    objective = RecordedObjective(lambda x: -3.0)
    # The second coordinate is fixed, including during mutation.
    problem = objective.problem(direction, low=[-2.0, 1.0], high=[0.0, 1.0])
    point, score = algorithm(epoch=2, population_size=4).solve(problem)

    points = np.array(objective.points)
    assert np.all(points >= problem["lb"])
    assert np.all(points <= problem["ub"])
    assert score == -3.0
    assert any(np.array_equal(point, evaluated) for evaluated in points)


@pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA])
def test_invalid_bounds_rejected_before_first_evaluation(algorithm):
    objective = RecordedObjective(np.sum)
    with pytest.raises(ValueError):
        algorithm().solve(objective.problem("min", low=[2.0], high=[1.0]))
    assert not objective.points


@pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA])
@pytest.mark.parametrize("direction", ["min", "max"])
def test_returns_best_observed_point_and_score(algorithm, direction, monkeypatch):
    # Force a new maximum in the first generation, independent of the RNG stream.
    if algorithm is GA and direction == "max":
        monkeypatch.setattr(GA, "_mutation", lambda self, strength: 2 * strength)
    objective = RecordedObjective(np.sum)
    solver = algorithm(epoch=2, population_size=4, seed=0)
    point, score = solver.solve(objective.problem(direction))

    best = min if direction == "min" else max
    assert score == best(objective.scores)
    assert any(
        value == score and np.array_equal(candidate, point)
        for candidate, value in zip(objective.points, objective.scores)
    )


@pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA])
def test_reading_results_does_not_evaluate_again(algorithm):
    objective = RecordedObjective(np.sum)
    solver = algorithm(epoch=2, population_size=4, seed=0)
    solver.solve(objective.problem("min"))
    calls = len(objective.scores)
    solver.get_best_solution()
    solver.get_best_score()
    solver.get_history()
    assert len(objective.scores) == calls


@pytest.mark.parametrize("direction", ["min", "max"])
def test_two_parent_roulette_favors_the_better_parent(direction, monkeypatch):
    # With two distinct scores, linear roulette assigns all weight to one parent.
    # Disable mutation so that the child identifies which one was selected.
    monkeypatch.setattr(GA, "_mutation", lambda self, strength: 0.0)
    objective = RecordedObjective(np.sum)
    solver = GA(epoch=1, population_size=2, seed=3)
    solver.solve(objective.problem(direction))
    best = min if direction == "min" else max
    assert objective.scores[-1] == best(objective.scores[:2])


@pytest.mark.parametrize("direction", ["min", "max"])
@pytest.mark.parametrize("scale", [1.0, np.finfo(float).max])
def test_roulette_weights_are_finite_normalized_and_ordered(direction, scale):
    solver = GA(minmax=direction)
    solver.scores = np.array([-scale, -scale / 2, 0, scale, np.nan, np.inf, -np.inf])
    with np.errstate(over="raise", invalid="raise"):
        weights = solver._selection_probabilities()
    assert np.isfinite(weights).all()
    assert np.all(weights >= 0)
    assert weights.sum() == pytest.approx(1.0)
    assert np.all(weights[4:] == 0)
    ordered = weights[:4] if direction == "max" else weights[:4][::-1]
    assert np.all(np.diff(ordered) > 0)


@pytest.mark.parametrize("value", [-4.0, 0.0, 7.0])
def test_tied_finite_parents_are_equally_likely(value):
    solver = GA(minmax="min")
    solver.scores = np.array([value, np.inf, value])
    np.testing.assert_array_equal(solver._selection_probabilities(), [0.5, 0.0, 0.5])


@pytest.mark.parametrize("direction", ["min", "max"])
@pytest.mark.parametrize("size, dimensions", [(1, 1), (2, 1), (5, 3)])
def test_ga_retains_best_pair_across_generations(direction, size, dimensions):
    best = min if direction == "min" else max
    for seed in range(20):
        objective = RecordedObjective(lambda x: x @ x - 1.0)
        solver = GA(epoch=4, population_size=size, seed=seed, max_evals=3 * size + 1)
        point, score = solver.solve(
            objective.problem(direction, [-1.0] * dimensions, [1.0] * dimensions)
        )
        assert len(objective.scores) == solver.n_evals == 3 * size + 1
        assert score == best(objective.scores)
        expected = objective.points[objective.scores.index(score)]
        np.testing.assert_array_equal(point, expected)
        point[:] = 99
        np.testing.assert_array_equal(solver.get_best_solution(), expected)
        history = solver.get_history()
        for epoch, start in enumerate(range(size, len(objective.scores), size)):
            end = start + size
            assert history["global_best_fitness_list"][epoch] == best(
                objective.scores[:end]
            )
            assert history["current_best_fitness_list"][epoch] == best(
                objective.scores[start:end]
            )


def test_ga_recovers_after_an_invalid_generation():
    scores = iter([1.0, 2.0, np.nan, np.inf, 0.0, 3.0])
    solver = GA(epoch=2, population_size=2, seed=10)
    _, score = solver.solve(RecordedObjective(lambda x: next(scores)).problem("min"))
    assert score == 0.0
    assert solver.n_failures == 2
    np.testing.assert_array_equal(
        solver.get_history()["global_best_fitness_list"], [1, 0]
    )


@pytest.mark.parametrize("direction", ["min", "max"])
def test_ga_reuses_elite_as_parent_after_worse_generation(direction, monkeypatch):
    solver = GA(epoch=2, population_size=1, seed=42)
    monkeypatch.setattr(solver, "_create_population", lambda: np.array([[0.5]]))
    # Move away from the optimum, then mutate the selected parent by zero.
    mutations = iter([0.25, 0.0])
    monkeypatch.setattr(solver, "_mutation", lambda strength: next(mutations))
    sign = 1 if direction == "min" else -1
    objective = RecordedObjective(lambda x: sign * (x[0] - 0.5) ** 2)
    solver.solve(objective.problem(direction, low=[0.0], high=[1.0]))
    np.testing.assert_array_equal(objective.points, [[0.5], [0.75], [0.5]])
    assert solver.n_evals == 3


@pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA])
def test_single_dimension(algorithm):
    objective = RecordedObjective(lambda x: x[0] ** 2)
    point, score = algorithm(epoch=2, population_size=4).solve(
        objective.problem("min", low=[-1.0], high=[1.0])
    )
    assert point.shape == (1,)
    assert score == min(objective.scores)
    assert score == pytest.approx(point[0] ** 2)


@pytest.mark.parametrize("algorithm", [PSO, IWPSO])
@pytest.mark.parametrize("direction", ["min", "max"])
def test_only_the_improving_particle_updates_its_record(
    algorithm, direction, monkeypatch
):
    # Particle 0 improves from 2 to 0 while particle 1 gets worse, from 1 to 3.
    sign = 1 if direction == "min" else -1
    objective = RecordedObjective(lambda x: sign * x[0])
    solver = algorithm(epoch=1, population_size=2)
    monkeypatch.setattr(solver, "_create_population", lambda: np.array([[2.0], [1.0]]))
    monkeypatch.setattr(solver, "_update_velocity", lambda: np.array([[-2.0], [2.0]]))
    solver.solve(objective.problem(direction, low=[0.0], high=[3.0]))

    scores = np.array(objective.scores).reshape(2, 2)
    points = np.array(objective.points).reshape(2, 2, 1)
    best_step = np.argmin(sign * scores, axis=0)
    np.testing.assert_array_equal(solver.p_best, scores[best_step, [0, 1]])
    np.testing.assert_array_equal(solver.p_best_coords, points[best_step, [0, 1]])


@pytest.mark.parametrize("algorithm", [PSO, IWPSO])
@pytest.mark.parametrize("direction", ["min", "max"])
def test_swarm_records_match_each_evaluated_batch(algorithm, direction):
    sign = 1 if direction == "min" else -1
    for seed in range(20):
        objective = RecordedObjective(lambda x: (x - 0.3) @ (x - 0.3))
        solver = algorithm(epoch=5, population_size=4, max_evals=18, seed=seed)
        point, score = solver.solve(objective.problem(direction))
        scores = np.array(objective.scores)
        points = np.array(objective.points)
        history = solver.get_history()
        assert len(scores) == 18
        # Reconstruct each particle's path, including the two-particle last step.
        for i in range(4):
            step = np.argmin(sign * scores[i::4])
            assert solver.p_best[i] == scores[i::4][step]
            np.testing.assert_array_equal(solver.p_best_coords[i], points[i::4][step])

        for epoch, start in enumerate(range(4, 18, 4)):
            end = start + 4
            current = start + np.argmin(sign * scores[start:end])
            best = np.argmin(sign * scores[:end])
            assert history["current_best_fitness_list"][epoch] == scores[current]
            assert history["global_best_fitness_list"][epoch] == scores[best]
            np.testing.assert_array_equal(
                history["current_best_list"][epoch], points[current]
            )
            np.testing.assert_array_equal(
                history["global_best_list"][epoch], points[best]
            )

        assert score == scores[best]
        np.testing.assert_array_equal(point, points[best])
        assert len(objective.points) == solver.n_evals == 18


@pytest.mark.parametrize("algorithm", [PSO, IWPSO])
def test_swarm_ties_retain_original_records_and_clip_positions(algorithm, monkeypatch):
    solver = algorithm(epoch=1, population_size=2)
    initial = np.array([[0.5], [-0.5]])
    monkeypatch.setattr(solver, "_create_population", initial.copy)
    monkeypatch.setattr(solver, "_update_velocity", lambda: np.array([[-3.0], [3.0]]))
    objective = RecordedObjective(lambda x: 1.0)
    point, _ = solver.solve(objective.problem("min", low=[-1.0], high=[1.0]))
    np.testing.assert_array_equal(objective.points[-2:], [[-1.0], [1.0]])
    point[:] = 99
    np.testing.assert_array_equal(solver.p_best_coords, initial)
    np.testing.assert_array_equal(solver.get_best_solution(), initial[0])
    np.testing.assert_array_equal(solver.get_current_best_solution(), [-1.0])


@pytest.mark.parametrize("algorithm", [PSO, IWPSO, GA])
@pytest.mark.parametrize(
    "value, direction", [(np.nan, "min"), (np.inf, "max"), (-np.inf, "min")]
)
def test_no_finite_evaluations(algorithm, value, direction):
    objective = RecordedObjective(lambda x: value)
    solver = algorithm(epoch=1, population_size=1)
    with (
        np.errstate(invalid="ignore"),
        pytest.raises(ValueError, match="(?i)finite|nan|inf"),
    ):
        solver.solve(objective.problem(direction))
    assert solver.n_failures == solver.n_evals == len(objective.scores) == 1


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="M2-03 history includes unused epochs after early stopping",
)
def test_history_ends_at_last_completed_epoch():
    objective = RecordedObjective(lambda x: 7.0)
    solver = PSO(epoch=8, population_size=2, early_stopping=2)
    solver.solve(objective.problem("min"))
    completed = len(objective.scores) // solver.population_size - 1
    history = solver.get_history()
    assert len(history["global_best_fitness_list"]) == completed
    assert history["global_best_fitness_list"][-1] == 7.0
