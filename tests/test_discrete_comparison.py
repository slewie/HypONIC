import random

import pytest

from benchmarks.discrete import development as dev
from benchmarks.discrete import search

pytestmark = pytest.mark.unit


def test_repaired_feedback_belongs_to_replacement():
    space = search.axes((3, 2))
    tpe = search.TPE(space, 18, 2, True)
    p = search.point(space, 0)
    t, _ = tpe.ask(p)
    tpe.study.tell(t, 42)
    new, repaired = tpe.ask(p)
    assert repaired and new.params != p
    actual = search.index(space, new.params)
    tpe.study.tell(new, actual)
    trials = tpe.study.get_trials()
    assert trials[1].value is None and trials[2].value == actual
    assert trials[2].params == new.params
    study = search.Study(
        space,
        method="pso",
        unique=True,
        initial=[p, p],
        seed=18,
        population_size=2,
        max_evals=2,
    )
    a, b = study.ask(2)
    assert b.params != a.params
    study.tell(a.id, 42)
    study.tell(b.id, actual)
    assert study.result.best_params == b.params


@pytest.mark.parametrize("method", search.METHODS)
def test_equal_start_and_hidden_table(method):
    train = [(v, v % 2, 0.01) for v in range(12)]

    def path():
        return search.walk(
            (2, 2, 3), 3, method, True, 10, 5, train.__getitem__, constrained=True
        )

    a = path()
    chosen = search.best(a, 10)
    assert chosen == min(p for p in a["ids"] if p % 2 == 0)
    assert a["ids"][:5] == search.start((2, 2, 3), 3, 5)
    assert len(set(a["ids"])) == 10 and a["seconds"] == 0.1
    test = train.copy()
    random.Random(12).shuffle(test)
    dev.hit(chosen, test)
    assert a["ids"] == path()["ids"]
    assert not dev.hit(chosen, [(1, 1, 1)] * 12)
    assert dev.prefix(a, train, 0) == 0


def test_no_feasible_choice():
    assert search.best({"ids": [1, 2], "observed": [(None, None), (2, 5)]}, 2) is None
    assert not dev.hit(None, [(1, 0, 0.1)])
    assert dev.hit(1, [(100, 0, 1), (105, 0, 1)])
