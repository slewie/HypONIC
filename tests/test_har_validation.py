from collections import Counter

import pytest
import numpy as np

from benchmarks.compare import single_worker
from benchmarks.har.model import Sample, Fold
from benchmarks.har.validation.select import Validation, SLICES, search
from benchmarks.har.validation.report import (
    DATA,
    influence,
    pick,
    read,
    screen,
    summary,
    tables,
)
from benchmarks.har.validation.transfer import audit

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


def test_quadratic_scores_match_direct_ridge_and_group_weighting():
    people, _, groups = design(14)
    rng = np.random.default_rng(42)
    ids = np.repeat(people, 12)
    data = Sample(rng.normal(size=(180, 105)), np.eye(6)[np.arange(180) % 6], ids)
    with single_worker():
        validation = Validation(data, groups)
        first = Fold.fit(
            data.subset(sorted(set(people) - set(groups[0]))), data.subset(groups[0])
        )
        for d in (1, 10, 50):
            point = rng.uniform(-1, 1, d)
            direct = validation.evidence(point, slice(0, 30))
            assert direct["folds"][0] == pytest.approx(first.evaluate(point))
            # Five validations per person in repeated CV, one in LOSO.
            assert np.average(
                direct["folds"], weights=[5] * 15 + [1] * 15
            ) == pytest.approx(np.mean(direct["people"]))
            for part in SLICES.values():
                score = validation.evidence(point, part)
                assert np.mean(score["folds"]) == pytest.approx(
                    np.mean(score["people"])
                )
        for m, d in (("Grid", 1), ("Random", 10), ("ACO", 10), ("GWO", 50)):
            for mode in SLICES:
                winner, trace = search(validation, m, d, 0, mode)
                assert winner["index"] == np.argmin([np.mean(s) for _, s in trace])
                assert winner["winner"]["x"] == trace[winner["index"]][0]


def test_fallback_is_specific_to_incumbent_and_budget():
    task = dict(
        accept=True,
        accept_alt=False,
        accept_short=True,
        Repeated=dict(winner={"x": [0.1]}, short={"x": [0.2]}),
        Grouped=dict(winner={"x": [0.3]}),
    )
    assert pick(task, "Conservative", "main") == [0.1]
    assert pick(task, "Conservative", "alternate") is None
    assert pick(task, "Conservative", "matched") == [0.2]
    assert pick(task, "Grouped", "matched") == [0.3]
    assert pick(task, "Repeated", "alternate") == [0.1]


def test_product_screen_rejects_do_nothing_and_wave_reversal():
    rows = [
        dict(
            panel=p,
            study="main",
            strategy=m,
            loss=0.3,
            accuracy=90.0,
            accuracy_delta=0.0,
            gain=g,
            harm=h,
            useful=0.0,
            change=0.0,
        )
        for p in PANELS
        for m, g, h in (("Grouped", -2.0, 0.4), ("Conservative", 0.0, 0.0))
    ]
    assert not screen(rows, "Conservative")["vs_center"]
    for r in rows[1::2]:
        r.update(gain=1.0, harm=0.25)
    assert all(screen(rows, "Conservative").values())
    for r in rows[1::2]:
        if r["panel"] >= 21:
            r["gain"] = -2.1
    assert not screen(rows, "Conservative")["waves"]


def test_archived_scope_weights_and_fallback(tmp_path):
    data = read()
    rows, gates = summary(data)
    assert len(rows) == 336
    assert [k for k, g in gates.items() if all(g.values())] == ["Conservative"]
    primary = [r for r in rows if r["panel"] >= 14 and r["study"] == "main"]
    conservative = [r for r in primary if r["strategy"] == "Conservative"]
    delta = np.mean(list(influence(data["panels"][14:]).values()))
    # Identical penalties are refitted once; center can be encoded in 1, 10 or 50D.
    centers = [
        c["loss"]
        for p in data["panels"][14:]
        for c in p["transfer"]["checks"]
        if not any(c["x"])
    ]
    assert len(centers) == 14
    base = np.mean(centers)
    assert delta == pytest.approx(base - np.mean([r["loss"] for r in conservative]))
    tables(data, tmp_path)
    for name in ("measurements.md", "panels.csv"):
        assert (tmp_path / name).read_bytes() == (DATA.parent / name).read_bytes()
    panel = data["panels"][0]
    panel["tasks"][0]["accept"] = not panel["tasks"][0]["accept"]
    with pytest.raises(ValueError, match="Fallback"):
        audit(panel, 0)
