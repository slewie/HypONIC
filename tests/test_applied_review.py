import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.applied import audit, report, sensitivity
from benchmarks.applied.protocol import TASKS
from benchmarks.legacy.repeat import sign_test

pytestmark = pytest.mark.integration
DATA = Path(audit.__file__).parent / "data"


def test_rejection_cutoffs_match_exact_signed_counts():
    for k, cutoff in enumerate(sensitivity.cutoffs(120)):
        if cutoff >= 0:
            assert sign_test(int(cutoff), k - int(cutoff)) <= 0.0125
        if cutoff + 1 <= k // 2:
            assert sign_test(int(cutoff + 1), k - int(cutoff + 1)) > 0.0125
    assert sensitivity.power(8, 0.25) == pytest.approx(0.75**8 * (0.75**8 + 0.25**8))
    assert sensitivity.power(120, 1) == 0
    assert sensitivity.power(48, 0.25) == pytest.approx(0.668, abs=0.001)


def test_ties_and_small_wins():
    samples = np.array([[1.0] * 8 + [0.0] * 2, [1.0] * 7 + [0.0] * 3])
    a = sensitivity.summarize(samples, 2)
    assert a["reject"] == 0.5 and a["useful"] == 0
    assert sensitivity.summarize(-samples, 2) == a
    assert sensitivity.summarize(np.ones((10, 48)) * 3, 2)["useful"] == 1
    assert not sensitivity.eligible(
        [dict(n=48, effect=2, extra=0, exact=0.799, reject=1, precise=1)]
    )


@pytest.mark.parametrize(
    "event,key,value",
    [
        ("start", "seed", 42),
        ("call", "id", 2),
        ("call", "point", [2, 0]),
        ("call", "feedback", 1),
        ("call", "elapsed", -1),
        ("call", "score", 999),
        ("end", "winner", 0),
        ("check", "total", 10000),
        ("finish", "seconds", 0),
    ],
)
def test_replay_rejects_bad_receipts(event, key, value):
    rows = [
        json.loads(line)
        for line in (DATA / "digits.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    next(item for e, item in rows if e == event)[key] = value
    with pytest.raises(ValueError):
        audit.reconstruct(TASKS[0], rows, rows[0][1])


@pytest.mark.parametrize("task", TASKS)
def test_archived_costs_without_fitting(task, monkeypatch):
    from sklearn.pipeline import Pipeline

    monkeypatch.setattr(Pipeline, "fit", lambda *a, **kw: pytest.fail())
    data = audit.read(task, DATA)
    assert len(data["runs"]) == 36
    assert len(data["checks"]) == 38
    assert sum(len(run["rows"]) for run in data["runs"]) == 2160
    p = report.estimate(data, 72)
    assert (p["calls"], p["folds"], p["refits"]) == (44640, 133926, 722)
    assert p["seconds"] > 0 and p["factor"] > 1


def test_rebuild_pilot_report(tmp_path, monkeypatch):
    from sklearn.pipeline import Pipeline

    monkeypatch.setattr(Pipeline, "fit", lambda *a, **kw: pytest.fail())
    report.generate(DATA, tmp_path)
    assert (tmp_path / "results.md").read_text(encoding="utf-8") == (
        DATA / "results.md"
    ).read_text(encoding="utf-8")
    assert len((tmp_path / "sensitivity.csv").read_text().splitlines()) == 193


def test_replay_checks_every_proposal():
    run = audit.search(
        TASKS[0],
        "Random",
        100,
        lambda p: dict(params=p, score=1.0, folds=[]),
    )
    audit.replay(TASKS[0], run)
    run["rows"][-1]["params"]["C"] = 20
    with pytest.raises(ValueError, match="physical proposal"):
        audit.replay(TASKS[0], run)
