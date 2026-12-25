import csv

import pytest

from benchmarks.report import ROOT, report

pytestmark = pytest.mark.integration


def test_saved_report_and_budgets():
    with (ROOT / "runs.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 * 20 * 4 * 3 + 5 * 4 + 1
    assert "\n".join(report(rows)) + "\n" == (ROOT / "results.md").read_text(
        encoding="utf-8"
    )
    for row in rows:
        calls = int(row["calls"])
        assert 0 < int(row["unique"]) <= calls
        if row["task"] == "diabetes":
            assert int(row["fits"]) == 3 * calls + 1
            assert row["test"]
        else:
            assert not row["test"] and int(row["fits"]) == 0


@pytest.mark.parametrize(
    "method,batch", [("random", 1), ("iwpso", 10), ("tpe", 1), ("tpe", 10)]
)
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
    (row,) = compare.run("sphere", "random", 1, 0, (2,))
    assert (row["calls"], row["unique"], row["errors"], row["best"]) == (2, 1, 1, 1)


@pytest.mark.slow
@pytest.mark.parametrize(
    "method,batch", [("random", 1), ("iwpso", 10), ("tpe", 1), ("tpe", 10)]
)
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


@pytest.mark.parametrize(
    "method,batch", [("random", 1), ("iwpso", 10), ("tpe", 1), ("tpe", 10)]
)
def test_first_failure_does_not_win(method, batch, monkeypatch):
    pytest.importorskip("optuna")
    from benchmarks import compare

    def objective(*args):
        if not hasattr(objective, "started"):
            objective.started = True
            raise TimeoutError
        return 2.0

    monkeypatch.setattr(compare, "numerical", objective)
    (row,) = compare.run("sphere", method, batch, 0, (20,))
    assert row["status"] == "complete" and row["calls"] == 20
    assert (row["errors"], row["reasons"], row["best"]) == (1, "TimeoutError", 2.0)


@pytest.mark.parametrize(
    "method,batch,calls", [("random", 1, 20), ("iwpso", 10, 10), ("tpe", 1, 20)]
)
def test_all_failed_has_no_winner(method, batch, calls, monkeypatch):
    pytest.importorskip("optuna")
    from benchmarks import compare

    monkeypatch.setattr(compare, "numerical", lambda *_: float("nan"))
    (row,) = compare.run("sphere", method, batch, 0, (20,))
    assert row["calls"] == row["errors"] == calls
    assert row["best"] == "" and row["status"] == "no_valid_score"


@pytest.mark.parametrize("phase", ["refit", "search", "interrupt"])
def test_failed_suite_keeps_costs_and_previous_report(phase, monkeypatch, tmp_path):
    pytest.importorskip("optuna")
    from benchmarks import compare

    def fail(model, config):
        if phase == "refit":
            model.fits += 1
            raise TimeoutError
        if phase == "interrupt":
            raise KeyboardInterrupt
        raise RuntimeError("unexpected")

    def suite():
        yield from compare.observations("sphere", "random", 1, 0, (2,))
        yield from compare.observations("diabetes", "default", 1, 0, (1,))

    for name in ("runs.csv", "results.md"):
        (tmp_path / name).write_text("previous")
    monkeypatch.setattr(compare, "ROOT", tmp_path)
    monkeypatch.setattr(compare, "suite", suite)
    monkeypatch.setattr(
        compare.Diabetes, "test" if phase == "refit" else "validate", fail
    )
    with pytest.raises(KeyboardInterrupt if phase == "interrupt" else RuntimeError):
        compare.main()
    for name in ("runs.csv", "results.md"):
        assert (tmp_path / name).read_text() == "previous"
    (journal,) = tmp_path.glob("*.partial.csv")
    with journal.open(encoding="utf-8") as file:
        first, failed = csv.DictReader(file)
    assert first["status"] == "complete"
    assert failed["calls"] == "1" and float(failed["seconds"]) >= 0
    if phase == "refit":
        assert failed["status"] == "refit_failed" and failed["fits"] == "4"
        assert failed["failure"] == "TimeoutError" and failed["test"] == ""
        assert float(failed["refit_seconds"]) >= 0
    else:
        assert failed["status"] == "search_failed" and failed["fits"] == "0"
        assert failed["failure"] == (
            "KeyboardInterrupt" if phase == "interrupt" else "RuntimeError"
        )


@pytest.mark.parametrize(
    "change",
    [
        {"task": "rastrign"},
        {"seed": "50"},
        {"batch": "9"},
        {"calls": "199"},
        {"method": "other"},
        {"best": "nan"},
        {"status": "incomplete"},
        {"status": ""},
        {"failure": "TimeoutError"},
        {"seconds": "-1"},
        {"fits": "1"},
        {"unique": "0"},
        {"errors": "1"},
    ],
)
def test_invalid_observation(change):
    with (ROOT / "runs.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    rows[0].update(change)
    with pytest.raises(ValueError):
        list(report(rows))


def test_missing_pair_or_duplicate_preserves_full_report(tmp_path):
    from benchmarks import report as summary

    with (ROOT / "runs.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    partial = [
        row
        for row in rows
        if not (
            row["task"] == "sphere"
            and row["batch"] == "10"
            and row["seed"] == "0"
            and row["calls"] == "200"
        )
    ]
    assert len(partial) == len(rows) - 2
    for name in ("runs.csv", "results.md"):
        (tmp_path / name).write_text("previous")
    path = tmp_path / "example.partial.csv"
    for data in (partial, rows + rows[:1]):
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
        with pytest.raises(ValueError):
            summary.main(path)
        assert path.exists()
        for name in ("runs.csv", "results.md"):
            assert (tmp_path / name).read_text() == "previous"


def test_thread_limits_restore_after_error():
    pytest.importorskip("optuna")
    import numexpr
    from threadpoolctl import threadpool_info

    from benchmarks.compare import single_worker

    previous = numexpr.get_num_threads()
    with pytest.raises(TimeoutError), single_worker():
        assert numexpr.get_num_threads() == 1
        assert all(pool["num_threads"] == 1 for pool in threadpool_info())
        raise TimeoutError
    assert numexpr.get_num_threads() == previous


def test_complete_journal_rebuilds_saved_report(tmp_path):
    from benchmarks import report as summary

    journal = tmp_path / "runs-test.partial.csv"
    journal.write_bytes((ROOT / "runs.csv").read_bytes())
    summary.main(journal)
    assert not journal.exists()
    assert (tmp_path / "runs.csv").read_bytes() == (ROOT / "runs.csv").read_bytes()
    assert (tmp_path / "results.md").read_text(encoding="utf-8") == (
        ROOT / "results.md"
    ).read_text(encoding="utf-8")
