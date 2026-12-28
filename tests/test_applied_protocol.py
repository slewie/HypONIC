from collections import Counter

import numpy as np
import pytest

from benchmarks.applied.protocol import METHODS, TASKS, schedule

pytestmark = pytest.mark.unit


def test_disjoint_balanced_starts():
    seen = set()
    for task in TASKS:
        for pilot, n in [(True, 6), (False, 120)]:
            plan = list(schedule(task, n, pilot=pilot))
            assert plan == list(schedule(task, n, pilot=pilot))
            assert len(set(plan)) == 6 * n
            seeds = {s for s, _ in plan}
            assert len(seeds) == n and not seeds & seen
            seen.update(seeds)
            for i in range(6):
                assert Counter(m for _, m in plan[i::6]) == dict.fromkeys(
                    METHODS, n // 6
                )


@pytest.mark.parametrize("task", TASKS)
def test_coordinate_contract(task):
    for x in (-1, 0, 1):
        point = np.full(len(task.keys), x)
        params = task.decode(point)
        assert params == task.decode(point + 2, 2)
        np.testing.assert_allclose(
            np.log10(list(params.values())),
            [a + (b - a) * (x + 1) / 2 for a, b in task.bounds],
        )
    for x in (np.nan, np.inf, 1.001, -1.001, True):
        with pytest.raises(ValueError):
            task.decode([x] * len(task.keys))
