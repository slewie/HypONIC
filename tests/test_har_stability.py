from collections import Counter

import numpy as np
import pytest

from benchmarks.har.model import GROUPS, TRANSFER, Sample, Fold
from benchmarks.har.report import DATA
from benchmarks.har.stability.diagnose import (
    selections,
    predictions,
    panel_results,
    Ridge,
)
from benchmarks.compare import single_worker
from benchmarks.har.stability.design import ORIGINAL, PANELS, PEOPLE, layout, subjects
from benchmarks.har.stability.summarize import ARCHIVE, read, tables
from benchmarks.har.stability.shrinkage import components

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


def test_original_selection_and_nested_budgets():
    pin = (DATA / "selection.sha256").read_text().strip()
    result = selections(DATA, pin, ORIGINAL, 0)
    assert result["calls"] == 9028
    for d in (10, 50):
        losses = [
            sum(result["rows"][f"{method}-{d}-0"]["folds"])
            for method in ("Prefix10", "Prefix30", "Prefix60", "Random")
        ]
        assert losses == sorted(losses, reverse=True)
    with pytest.raises(ValueError, match="split"):
        selections(DATA, pin, ORIGINAL, 1)


def test_full_gram_and_intercept_when_basis_is_fixed():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(240, 100)) + 2
    y = rng.normal(size=(240, 6))
    mask = np.arange(len(z)) < 180
    x = np.linspace(-0.5, 0.5, 10)
    design = np.column_stack([np.ones(len(z)), z])
    reg = np.diag(np.r_[0, 10 ** (-2 + 4 * x.repeat(10))])
    a = design[mask]
    weights = np.linalg.solve(a.T @ a + sum(mask) * reg, a.T @ y[mask])
    np.testing.assert_allclose(
        Ridge(z, y, mask).predict(x), design @ weights, atol=1e-10
    )


def test_diagnostics_keep_transfer_out_of_cv():
    rng = np.random.default_rng(11)
    people = np.repeat(PEOPLE, 12)
    sample = Sample(
        rng.normal(size=(len(people), 105)),
        np.eye(6)[np.arange(len(people)) % 6],
        people,
    )
    groups, test = layout(0, 0)
    outer = sample.subset(test)
    with single_worker():
        fold = Fold.fit(sample.subset(subjects(groups)), outer)
        size, alignment, _ = components(fold)
        assert np.mean(size - alignment) == pytest.approx(
            fold.evaluate(np.zeros(1)) - fold.evaluate(np.array([0.5]))
        )
        points = {"a": np.zeros(1), "b": np.ones(10) * 0.2}
        before = predictions(sample, groups, test, points)
        picks = []
        for v in (0, 1):
            cv = predictions(sample, *layout(0, v), points)
            picks.append(
                dict(
                    pin=str(v),
                    rows={
                        k: dict(folds=cv[k]["cv"], x=x.tolist())
                        for k, x in points.items()
                    },
                )
            )
        paired = panel_results(sample, 0, picks)
        assert paired[0]["pin"] == "0"
        assert paired[0]["rows"]["a"]["alternate"] == paired[1]["rows"]["a"]["cv"]
        assert "full" not in picks[0]["rows"]["a"]
        sample.x[np.isin(people, test)] *= 10
        after = predictions(sample, groups, test, points)
    for name, x in points.items():
        assert before[name]["cv"] == after[name]["cv"]
        assert before[name]["full"] != after[name]["full"]
        assert np.mean(before[name]["full"]) == pytest.approx(fold.evaluate(x))
        assert np.mean(before[name]["cv"]) == pytest.approx(
            np.mean(before[name]["people"])
        )


def test_stored_tables(tmp_path):
    data = read()
    tables(data, tmp_path)
    for name in ("methods.csv", "splits.csv", "participants.csv"):
        assert (tmp_path / name).read_bytes() == (ARCHIVE.parent / name).read_bytes()


def test_pilot_reversal_is_not_universal():
    from benchmarks.har.stability.summarize import summary

    data = read()
    results = [
        summary(i, v, q)
        for i, pair in enumerate(data["panels"])
        for v, q in enumerate(pair)
    ]
    assert results[-2]["wins_cv"] == 75 and results[-2]["wins_full"] == 0
    assert results[-1]["wins_full"] == 2
    assert sum(r["wins_full"] == 0 for r in results[:-2]) == 2
    assert sum(r["wins_full"] for r in results[:-2]) == 711
    assert not any(r[m + "_quality_only"] for r in results for m in ("ACO", "GWO"))
