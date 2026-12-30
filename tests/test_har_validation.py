from collections import Counter

import pytest

from benchmarks.har.stability.design import PEOPLE, layout, subjects
from benchmarks.har.validation.design import PANELS, allow, design

pytestmark = pytest.mark.integration


def test_fresh_panels_balanced_no_subject_leakage():
    panels = set()
    for panel in PANELS:
        dev, outer, folds = design(panel)
        assert sorted(dev + outer) == list(PEOPLE)
        assert len(dev) == 15 and len(outer) == 6
        panels.add(outer)
        assert len(set(map(frozenset, folds))) == 30
        for start in range(0, 15, 3):
            assert subjects(folds[start : start + 3]) == dev
        assert subjects(folds[15:]) == dev
        if panel < 14:
            for i in range(2):
                assert (tuple(folds[3 * i : 3 * i + 3]), outer) == layout(panel, i)
    assert len(panels) == 28
    assert Counter(p for i in range(14, 28) for p in design(i)[1]) == Counter(
        {p: 4 for p in PEOPLE}
    )


def test_conservative_requires_size_people_and_repeats():
    base = dict(folds=[100] * 15, people=[100] * 15)
    win = dict(folds=[98] * 12 + [100] * 3, people=[98] * 10 + [100] * 5)
    assert allow(win, base)
    assert not allow(base, base)
    assert not allow(dict(win, people=[90] * 9 + [100] * 6), base)
    assert not allow(dict(win, folds=[80] * 9 + [100] * 6), base)
    assert not allow(dict(win, folds=[99.1] * 15), base)
