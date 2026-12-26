from xml.etree import ElementTree

import pytest

from benchmarks.discrete import analysis as a

pytestmark = pytest.mark.unit


def test_paired_binary_results_and_two_model_decision():
    series = {10: True, 11: True, 12: False, 13: False}
    other = {13: False, 11: False, 10: True, 12: True}
    c = a.pairs(series, other)
    assert c["wins"] == c["losses"] == 1 and c["ties"] == 2 and c["delta"] == 0
    assert a.pairs(series, series)["lo"] == a.pairs(series, series)["hi"] == 0
    pos = a.pairs({0: True}, {0: False})
    neg = a.pairs({0: False}, {0: True})
    assert a.recommend([pos, pos]) and not a.recommend([pos, neg])
    assert not a.recommend([pos]) and not a.recommend([pos, dict(delta=5, lo=0)])
    with pytest.raises(ValueError, match="matched"):
        a.pairs(series, {1: True})


def test_denominators_repeated_picks_and_empty_reference():
    rows = [
        dict(seed=i, ids=[0, 1] * 5, width=5, cpu_us=[100] * 10, picks=[p, p])
        for i, p in enumerate((0, 0, 1, None))
    ]
    train = [(11, 0, 1), (12, 5, 1)]
    test = [(10, 0, 1), (9, 2, 1)]
    s = a.score(rows, 10, train, test)
    assert sum(s["hits"].values()) == 2 and len(s["hits"]) == 4
    assert s["gaps"] == [0, 0] and s["frequency"] == 2 and s["distinct"] == 2
    assert s["first"] == [5.0001] * 4 and s["fees"] == [10.0001] * 4
    failed = [(None, None, 1), (8, 1, 1)]
    s = a.score(rows, 10, failed, failed)
    assert s["reference"] is None and not s["gaps"] and not s["first"]
    assert not any(s["hits"].values())
    with pytest.raises(ValueError, match="one search"):
        a.score(rows + rows, 10, train, test)


def test_analysis_and_chart_are_derived():
    models = {name: a.report.load(name) for name in a.PLAN["models"]}
    assert a.render(models) == (a.ROOT / "analysis.md").read_text(encoding="utf-8")
    svg = a.chart(models)
    ElementTree.fromstring(svg)
    assert svg == (a.ROOT / "success.svg").read_text(encoding="utf-8")


def test_uniform_success_includes_ties_and_ineligible_points():
    from itertools import permutations

    train = [(1, 0, 1), (1, 0, 1), (0, 1, 1), (2, 0, 1)]
    test = [(8, 0, 1), (12, 0, 1), (9, 0, 1), (8, 1, 1)]
    for n in range(1, 5):
        seq = list(permutations(range(4), n))

        def hit(ids):
            p = min(
                (i for i in ids if not train[i][1]),
                key=lambda i: train[i][0],
                default=None,
            )
            return p == 0

        assert a.uniform_success(train, test, n) == pytest.approx(
            sum(map(hit, seq)) / len(seq)
        )
    assert a.uniform_success(train, [(1, 1, 1)] * 4, 2) is None
    with pytest.raises(ValueError):
        a.uniform_success(train, test, 5)


def test_development_report_is_derived():
    assert a.dev.render(a.ROOT / "paths.jsonl") == (
        a.ROOT / "development.md"
    ).read_text(encoding="utf-8")
