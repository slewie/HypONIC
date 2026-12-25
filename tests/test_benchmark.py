import csv

import pytest

from benchmarks.report import ROOT, report


def test_saved_report_and_budgets():
    with (ROOT / "runs.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 * 20 * 4 * 3 + 5 * 4 + 1
    assert "\n".join(report(rows)) + "\n" == (ROOT / "results.md").read_text(encoding="utf-8")
    for row in rows:
        calls = int(row["calls"])
        assert 0 < int(row["unique"]) <= calls
        if row["task"] == "diabetes":
            assert int(row["fits"]) == 3 * calls + 1
            assert row["test"]
        else:
            assert not row["test"] and int(row["fits"]) == 0


@pytest.mark.parametrize("method,batch", [("random", 1), ("iwpso", 10), ("tpe", 1), ("tpe", 10)])
def test_run_checkpoints(method, batch):
    pytest.importorskip("optuna")
    from benchmarks.compare import run
    a, b = run("sphere", method, batch, 0, (10, 20))
    assert (a["calls"], b["calls"]) == (10, 20)
    assert a["best"] >= b["best"] >= 0
    assert not b["errors"]


def test_failed_calls_and_duplicates_count(monkeypatch):
    pytest.importorskip("optuna")
    from benchmarks import compare
    monkeypatch.setattr(compare, "decode", lambda *_: {"x": 0})
    scores = iter([1.0, float("nan")])
    monkeypatch.setattr(compare, "numerical", lambda *_: next(scores))
    row, = compare.run("sphere", "random", 1, 0, (2,))
    assert (row["calls"], row["unique"], row["errors"], row["best"]) == (2, 1, 1, 1)


@pytest.mark.parametrize("method,batch", [("random", 1), ("iwpso", 10), ("tpe", 1), ("tpe", 10)])
def test_holdout_cannot_affect_validation_or_choice(method, batch, monkeypatch):
    pytest.importorskip("optuna")
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split

    from benchmarks import compare

    x, y = load_diabetes(return_X_y=True, scaled=False)
    _, holdout = train_test_split(range(len(y)), test_size=0.2, random_state=42)

    def raw_data(*, return_X_y, scaled):
        assert return_X_y and not scaled
        return x, y

    monkeypatch.setattr(compare, "load_diabetes", raw_data)
    refit = compare.Diabetes.test
    winners = []

    def record(model, config):
        winners.append(config.copy())
        return refit(model, config)

    monkeypatch.setattr(compare.Diabetes, "test", record)

    def choose():
        (row,) = compare.run("diabetes", method, batch, 3, (20,))
        return row["best"], winners[-1], row["test"]

    score, winner, test = choose()
    x[holdout, 2] += 1
    assert choose()[:2] == (score, winner)
    y[holdout] += 1000
    new_score, new_winner, new_test = choose()
    assert (new_score, new_winner) == (score, winner)
    assert new_test != test
    assert len(winners) == 3
