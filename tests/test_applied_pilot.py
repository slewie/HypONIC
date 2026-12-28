import json

import pytest

from benchmarks.applied import pilot
from benchmarks.applied.protocol import TASKS

pytestmark = pytest.mark.integration


def test_measurement_deadline_leaves_partial_journal(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "PILOT_LIMIT", 0)
    monkeypatch.setattr(pilot, "environment", lambda: {})
    out = tmp_path / "stopped"
    with pytest.raises(TimeoutError):
        pilot.main(out)
    assert not (out / "environment.json").exists()
    assert [
        json.loads(line)[0] for line in (out / "digits.jsonl").read_text().splitlines()
    ] == ["environment", "split", "aborted"]
    with pytest.raises(FileExistsError):
        pilot.main(out)


def test_freeze_precedes_checks(monkeypatch):
    events = []

    def evaluate(task, data, params, deadline, progress):
        return dict(params=params, score=sum(params.values()), folds=[])

    monkeypatch.setattr(pilot.objectives, "evaluate", evaluate)

    def refit(*args):
        assert any(e == "frozen" for e, _ in events)
        return dict(loss=0)

    monkeypatch.setattr(pilot.objectives, "refit", refit)
    monkeypatch.setattr(pilot, "schedule", lambda t: [(99, "Random")])
    pilot.collect(TASKS[1], lambda e, r: events.append((e, r)))
    assert sum(e == "call" for e, _ in events) == 60
    assert sum(e == "check" for e, _ in events) == 3
    assert events[-1][0] == "finish"
