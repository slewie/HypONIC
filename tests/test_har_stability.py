from collections import Counter

import numpy as np
import pytest

from benchmarks.har.model import GROUPS, TRANSFER, Sample, Fold
from benchmarks.har.report import DATA
from benchmarks.har.stability.diagnose import selections, predictions, Ridge
from benchmarks.compare import single_worker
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
        points = {"a": np.zeros(1), "b": np.ones(10) * 0.2}
        before = predictions(sample, groups, test, points)
        sample.x[np.isin(people, test)] *= 10
        after = predictions(sample, groups, test, points)
    for name, x in points.items():
        assert before[name]["cv"] == after[name]["cv"]
        assert before[name]["full"] != after[name]["full"]
        assert np.mean(before[name]["full"]) == pytest.approx(fold.evaluate(x))
        assert np.mean(before[name]["cv"]) == pytest.approx(
            np.mean(before[name]["people"])
        )
