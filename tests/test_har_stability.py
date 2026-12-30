from collections import Counter

import pytest

from benchmarks.har.model import GROUPS, TRANSFER
from benchmarks.har.stability.design import ORIGINAL, PANELS, PEOPLE, layout, subjects

pytestmark = pytest.mark.integration


def test_panels_are_balanced_and_disjoint_from_development():
    panels = set()
    counts = Counter()
    for i in range(PANELS):
        folds, people = layout(i, 0)
        alternate, same = layout(i, 1)
        assert people == same and set(people) != set(TRANSFER)
        panels.add(people)
        counts.update(people)
        assert len(people) == 6
        assert subjects(folds) == subjects(alternate)
        assert not {frozenset(g) for g in folds} & {frozenset(g) for g in alternate}
        for groups in (folds, alternate):
            assert [len(g) for g in groups] == [5, 5, 5]
            assert sorted(subjects(groups) + people) == list(PEOPLE)
    assert len(panels) == 14
    assert counts == Counter({p: 4 for p in PEOPLE})
    assert layout(ORIGINAL, 0) == (GROUPS, TRANSFER)
    assert layout(ORIGINAL, 1)[1] == TRANSFER
