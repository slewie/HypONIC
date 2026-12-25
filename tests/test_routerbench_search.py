from dataclasses import asdict

import numpy as np
import pytest

from benchmarks.routerbench.compare import (
    Run,
    oracle,
    runs,
    select,
    trajectory,
    winners,
)
from benchmarks.routerbench.protocol import METHODS, Limits, Outcomes, Score

pytestmark = pytest.mark.integration


class Toy:
    limits = Limits(1, 5, 10)
    prompts = ["tiny"]

    def score(self, policy):
        return Score(int(policy.cut <= 20), policy.alpha + 1)


@pytest.mark.parametrize("method,batch", METHODS)
def test_seeded_checkpoints_and_failures(method, batch):
    run = Run(method, 7, batch)
    first = trajectory(run, Toy(), 20)
    other = trajectory(run, Toy(), 20)
    assert [r["policy"] for r in first] == [r["policy"] for r in other]
    assert [r["score"] for r in first] == [r["score"] for r in other]
    first[0].update(score=None, error="TimeoutError")
    rows = list(winners(run, first, Toy.limits, (10, 20)))
    assert [r["calls"] for r in rows] == [10, 10, 20, 20]
    assert all(r["errors"] == 1 for r in rows)
    with pytest.raises(ValueError, match="Incomplete"):
        list(winners(run, first[1:], Toy.limits, (20,)))


def test_random_exhaustion_and_missing_pair():
    run = Run("random", 0)
    events = trajectory(run, Toy(), 700)
    row = next(winners(run, events, Toy.limits, (700,)))
    assert row["unique"] == row["calls"] == 688
    with pytest.raises(ValueError, match="Missing"):
        select([dict(run=asdict(run), events=events)], Toy.limits)


def test_oracle_has_no_search_run():
    panel = Outcomes(
        np.array([[1, 0], [1, 1], [0, 1], [0, 0]]),
        np.array([[2, 1], [1, 2], [1, 2], [2, 1]]),
    )
    assert oracle(panel).tolist() == [False, False, True, True]
    assert all(run.method != "oracle" for run in runs())
