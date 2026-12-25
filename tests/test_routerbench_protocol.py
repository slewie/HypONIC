import numpy as np
import pytest

from benchmarks.routerbench.protocol import Outcomes, Score

pytestmark = pytest.mark.unit


def test_hand_scored_routes_and_unreachable_constraints():
    panel = Outcomes(
        np.array([[1, 0], [0, 1], [0, 1], [0, 1]]),
        np.array([[1, 4], [1, 4], [1, 4], [1, 4]]),
    )
    routes = [
        [False] * 4,
        [True] * 4,
        [False, True, True, False],
        [False] * 2 + [True] * 2,
    ]
    scores = [panel.score(np.array(route)) for route in routes]
    assert scores == [Score(1, 4), Score(3, 16), Score(3, 10), Score(3, 10)]
    limits = panel.limits()
    assert (limits.floor, limits.cap) == (3, 12)
    for target in ("quality", "price"):
        assert min(range(4), key=lambda i: limits.rank(scores[i], target)) == 2
    assert limits.loss(scores[0]) > limits.loss(scores[1]) > limits.loss(scores[2])
    assert not limits.feasible(scores[0], "quality")
    assert not limits.feasible(scores[1], "price")
    assert limits.rank(Score(2, 8), "quality") < limits.rank(Score(1, 4), "quality")
    assert limits.rank(Score(2, 13), "price") < limits.rank(Score(4, 16), "price")


def test_floor_drops_only_one_correct_answer_per_hundred():
    panel = Outcomes(np.ones((199, 2)), np.ones((199, 2), dtype=int))
    assert panel.limits().floor == 198
    with pytest.raises(ValueError):
        panel.score(np.zeros(199, dtype=int))
