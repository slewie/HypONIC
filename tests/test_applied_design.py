import itertools
from math import comb

import pytest

from benchmarks.applied import report, sensitivity as s
from benchmarks.applied.protocol import ARCHIVE, TASKS, schedule

pytestmark = pytest.mark.unit


def test_joint_probability_and_controls():
    expected = sum(comb(96, k) * 0.375**k * 0.625 ** (96 - k) for k in range(61, 97))
    assert s.practical_probability(96, 0.5) == pytest.approx(expected, rel=1e-12)
    assert expected < 3e-7 and s.power(96, 0.5) > 0.8
    for ties, win, share in [(1, 0.75, 1), (0, 0, 1), (0, 0.75, 0)]:
        assert s.practical_probability(96, ties, win, share) == 0
    assert s.practical_probability(96, 0, 1, 1) == 1
    assert not s.practical_sizes(
        list(s.practical_scenarios(TASKS[0], "ACO", [0] * 3 + [1] * 3))
    )
    assert 96 in s.practical_sizes(
        list(s.practical_scenarios(TASKS[0], "ACO", [1] * 6))
    )


def test_median_gate_implies_sign_rejection_including_ties():
    for n in s.SIZES:
        required = n - s.cutoffs(n)[n]
        for wins in range(required, n + 1):
            for losses in range(n - wins + 1):
                assert losses <= s.cutoffs(n)[wins + losses]


def test_fresh_seeds_and_read_only_archive(tmp_path):
    plans = [
        set(seed for seed, _ in schedule(task, n, pilot=pilot, **kw))
        for task, kw, (pilot, n) in itertools.product(
            TASKS, ({}, dict(version=ARCHIVE)), ((True, 6), (False, 120))
        )
    ]
    assert sum(map(len, plans)) == len(set.union(*plans))
    with pytest.raises(ValueError, match="v1 archive"):
        report.generate(
            tmp_path, report.Path(report.__file__).parent / "data", reassess=True
        )
