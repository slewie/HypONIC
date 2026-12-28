import json
from unittest.mock import patch

import pytest
from sklearn.pipeline import Pipeline

from benchmarks.applied import pilot, audit, objectives as obj
from benchmarks.applied.protocol import TASKS, VERSION

pytestmark = pytest.mark.integration
TASK = TASKS[1]


def recorded(tmp_path, monkeypatch, after, crash=False):
    monkeypatch.setattr(pilot, "TASKS", (TASK,))
    monkeypatch.setattr(
        pilot,
        "schedule",
        lambda t: [(12, "Random")] if after < 9 and after != 6 else [],
    )
    monkeypatch.setattr(pilot, "environment", lambda: {})
    done = 0
    original = Pipeline.fit

    def track(self, *args, **kwargs):
        nonlocal done
        if crash and done == after:
            raise KeyboardInterrupt
        result = original(self, *args, **kwargs)
        done += 1
        return result

    monkeypatch.setattr(Pipeline, "fit", track)
    real_fit = obj.fit

    def finish(*args, **kwargs):
        result = real_fit(*args, **kwargs)
        if not crash and done == after:
            monkeypatch.setattr(obj, "perf_counter", lambda: float("inf"))
        return result

    monkeypatch.setattr(obj, "fit", finish)
    with pytest.raises(KeyboardInterrupt if crash else TimeoutError):
        pilot.main(tmp_path / "out")
    records = [
        json.loads(line)
        for line in (tmp_path / "out" / "diabetes.jsonl").read_text().splitlines()
    ]
    assert done == after
    assert records[-1][0] == "aborted"
    summary = records[-1][1]
    assert (summary["finished"], summary["unknown"], summary["failed"]) == (
        after,
        int(crash),
        0,
    )
    assert sum(e == "fit_end" for e, _ in records) == after
    return records


@pytest.mark.parametrize(
    "after,stage", [(1, "control"), (7, "call"), (8, "call"), (9, "calibration")]
)
def test_timeout_between_fits(tmp_path, monkeypatch, after, stage):
    events = recorded(tmp_path, monkeypatch, after)
    assert events[-2][0] == "fit_end"
    key = next(d for e, d in reversed(events) if e == "begin")
    assert key["stage"] == stage
    if stage == "call":
        assert key["call_id"] == 1 and not any(e == "call" for e, d in events)


@pytest.mark.parametrize("after,stage", [(6, "check"), (7, "call"), (9, "calibration")])
def test_unconfirmed_fit(tmp_path, monkeypatch, after, stage):
    events = recorded(tmp_path, monkeypatch, after, crash=True)
    assert events[-2][0] == "fit_start"
    assert next(d for e, d in reversed(events) if e == "begin")["stage"] == stage


def test_interrupted_refit(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "TASKS", (TASK,))
    monkeypatch.setattr(pilot, "schedule", lambda t: [])
    monkeypatch.setattr(pilot, "environment", lambda: {})
    with (
        patch.object(obj, "refit", side_effect=TimeoutError),
        pytest.raises(TimeoutError),
    ):
        pilot.main(tmp_path / "out")
    events = [
        json.loads(line)
        for line in (tmp_path / "out" / "diabetes.jsonl").read_text().splitlines()
    ]
    assert events[-2][1]["stage"] == "check"
    assert events[-1][1]["finished"] == 6 and events[-1][1]["unknown"] == 0


def test_complete_receipts_checked_once(monkeypatch):
    def short(*args, **kwargs):
        return [(12, "Random")]

    monkeypatch.setattr(pilot, "schedule", short)
    monkeypatch.setattr(audit, "schedule", short)
    meta = {"protocol": VERSION}
    events = [("environment", meta)]
    pilot.collect(TASK, lambda e, d: events.append((e, d)))
    events = json.loads(json.dumps(events))
    assert len(audit.reconstruct(TASK, events, meta)["checks"]) == 3
    next(d for e, d in events if e == "fit_end")["seconds"] += 1
    with pytest.raises(ValueError, match="Different fit"):
        audit.reconstruct(TASK, events, meta)
