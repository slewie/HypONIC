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


def test_development_verify_checks_decisions_and_leaves_file_intact(
    tmp_path, monkeypatch
):
    import json

    path = tmp_path / "tiny"
    row = dict(ids=[0, 1, 2], cpu_us=[1, 2, 3], repairs=[2], method="tpe", unique=True)
    monkeypatch.setattr(dev, "trajectories", lambda: iter([dict(row)]))
    monkeypatch.setattr(dev, "replay", lambda p: iter(()))
    for key, value in (("repairs", []), ("ids", [0, 2, 1])):
        path.write_text(json.dumps({**row, key: value}))
        with pytest.raises(ValueError, match="mismatch"):
            dev.verify(path)
    path.write_text(json.dumps(dict(row, cpu_us=[5, 6, 7])))
    before = path.read_bytes()
    dev.verify(path)
    assert path.read_bytes() == before
    for bad in ([-1], [3], [1, 1], [True]):
        with pytest.raises(ValueError, match="replacement"):
            search.check_repairs(dict(row, repairs=bad), 1)


def test_next_proposal_is_charged_at_next_ask(monkeypatch):
    from hyponic.optimizers.discrete import Local

    original = Local._propose
    now = 0

    def delayed(self):
        nonlocal now
        now += 1
        return original(self)

    monkeypatch.setattr(Local, "_propose", delayed)
    monkeypatch.setattr(search, "perf_counter", lambda: now)
    row = search.walk((4, 4), 2, "local", True, 15, 5, lambda i: (i, 0, 1.0))
    assert row["cpu_us"] == [0] * 5 + [1000000] * 5 + [2000000] * 5
    assert dev.prefix(row, [(i, 0, 1) for i in range(16)], 10.5) == 5


def test_repeated_timing_uses_complete_batch_medians():
    from benchmarks.discrete import clocks

    r = dict(
        task="short",
        k=0,
        seed=1,
        unique=True,
        method="local",
        ids=[0, 1, 2, 3],
        width=2,
    )
    k = clocks.key("development", r)
    data = {k: [[2, 9], [3, 7], [20, 21]]}
    assert clocks.apply(data, "development", r)["cpu_us"] == [3, 3, 9, 9]
    data[k][0] = [4, 3]
    with pytest.raises(ValueError, match="timing"):
        clocks.apply(data, "development", r)


def test_operator_counts_match_the_recorded_searches():
    from benchmarks.discrete import operators

    rows = [
        line.split("|")[1:-1]
        for line in operators.render()
        if line.startswith("| ") and not line.startswith("| Task")
    ]
    assert len(rows) == 24
    assert all(sum(map(int, r[3:8])) == 150 for r in rows)
    short = next(
        r for r in rows if r[0].strip() == "short" and r[1].strip() == "no_mutation"
    )
    assert int(short[5]) == 75 and int(short[6]) == 0 and int(short[8]) > 0
