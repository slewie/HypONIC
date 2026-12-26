import numpy as np
import pytest

from benchmarks.gpu.population import optimize, sphere
from hyponic import IWPSO

pytestmark = pytest.mark.integration


def compare(xp, budget, script=None):
    p, d, seed = 5, 3, 7
    gen = np.random.default_rng(seed)
    shape = (min(p, budget), d)
    tape = [gen.uniform(-1, 1, shape), gen.uniform(-2, 2, shape)]
    tape.extend(gen.random(2) for _ in range((budget - 1) // p))
    scalar = IWPSO(epoch=30, population_size=p, seed=seed, max_evals=budget)
    values = iter(script) if script is not None else None

    def objective(x):
        return np.mean(x * x) if values is None else next(values)

    scalar.initialize(
        dict(fit_func=objective, lb=[-1.0] * d, ub=[1.0] * d, minmax="min")
    )

    def check(used, state):
        if used > p:
            scalar.evolve((used - 1) // p - 1)
        assert used == scalar.n_evals
        assert state.failures.item() == scalar.n_failures
        for key in state._fields[:-1]:
            current = getattr(state, key)
            if xp is not np:
                assert current.is_cuda
                current = current.cpu().numpy()
            np.testing.assert_allclose(
                current, getattr(scalar, key), rtol=1e-10, atol=1e-10
            )

    def score(batch):
        if script is None:
            return sphere(batch)
        i = score.offset
        score.offset += len(batch)
        y = np.array(script[i : score.offset], dtype=float)
        return y if xp is np else xp.tensor(y, device="cuda")

    score.offset = 0
    result = optimize((p, d), budget, seed, score, xp=xp, tape=tape, observe=check)
    assert result.evaluations == scalar.n_evals == budget
    assert result.failures == scalar.n_failures
    np.testing.assert_allclose(
        result.position, scalar.get_best_solution(), rtol=1e-10, atol=1e-10
    )
    assert result.score == pytest.approx(scalar.get_best_score(), abs=1e-10, rel=1e-10)


def exercise(xp):
    compare(xp, 3)
    compare(xp, 28)
    compare(xp, 13, [np.nan, 1, 1, -np.inf, np.inf] + [np.nan] * 5 + [1, 0, 0])
    with pytest.raises(ValueError, match="No finite"):
        optimize((3, 4), 7, 0, lambda x: x[:, 0] * np.nan, xp=xp)


def test_numpy_matches_scalar():
    exercise(np)
    size = (7, 5)
    result = optimize(size, 53, 4)
    scalar = IWPSO(epoch=20, population_size=7, max_evals=53, seed=4)
    point, value = scalar.solve(
        dict(
            fit_func=lambda x: np.mean(x * x), lb=[-1.0] * 5, ub=[1.0] * 5, minmax="min"
        )
    )
    np.testing.assert_allclose(result.position, point)
    assert result.score == pytest.approx(value)
    with pytest.raises(ValueError, match="FP64"):
        optimize(size, 10, 1, lambda x: x)
    with pytest.raises(ValueError, match="Positive"):
        optimize(size, 0, 1)


@pytest.mark.gpu
def test_eager_cuda_matches_scalar():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    exercise(torch)
