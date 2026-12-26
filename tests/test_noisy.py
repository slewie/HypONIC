import json
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from benchmarks.noisy.calibrate import estimate
from benchmarks.noisy.workload import BASE, CAP, GRID, Workload, retrieve

pytestmark = pytest.mark.unit
ROOT = Path(__file__).parents[1] / "benchmarks" / "noisy"


def test_calibration_precedes_evaluation():
    pilot = json.loads((ROOT / "pilot.json").read_text())
    plan = json.loads((ROOT / "protocol.json").read_text())
    stats = estimate(pilot["blocks"])
    assert stats["relative_q75"] == plan["close"]
    assert stats["paired_sd"] == pilot["paired_sd"]
    assert (2.8 * stats["paired_sd"] / plan["practical"]) ** 2 <= plan["evaluation"][
        "blocks"
    ]


def test_exact_tiles_ties_and_memory():
    with threadpool_limits(limits=1):
        job = Workload(100)
        for h, w in GRID:
            result, peak = retrieve(job.queries, job.docs, (h, w))
            np.testing.assert_array_equal(result, job.reference)
            assert peak == h * w * 4
    assert BASE == 14 and min(h * w * 4 for h, w in GRID) < CAP < max(
        h * w * 4 for h, w in GRID
    )
    ids, _ = retrieve(np.ones((3, 1)), np.array([[1], [3], [3]]), (2, 2))
    assert ids.tolist() == [1, 1, 1]


def outcome(config, latency=100):
    h, w = GRID[config]
    return dict(status="ok", latency=latency, peak=h * w * 4, work=latency + 1)


def test_reservations_survive_restart_and_billing_is_idempotent():
    from benchmarks.noisy.ledger import Ledger

    key = dict(session="pilot", block=4, phase="search", limit=3)
    log = Ledger(**key)
    log.settle(log.reserve(2, "first"), outcome(2))
    for role in ("cached", "forbidden", "first"):
        with pytest.raises(ValueError):
            log.reserve(2, role)
    failed = log.reserve(3, "first")
    log = Ledger.restore(json.loads(json.dumps(log.snapshot())), **key)
    assert log.remaining == 1
    error = dict(status="error", work=12, latency=None, peak=None)
    log.settle(failed, error)
    log.settle(failed, error)
    with pytest.raises(ValueError, match="Conflicting"):
        log.settle(failed, outcome(3))
    log.settle(log.reserve(2, "repeat"), outcome(2, 70))
    assert log.remaining == 0
    batches = [dict(attempts=[0, 1], coordinator=4), dict(attempts=[2], coordinator=2)]
    bill = log.bill(batches, 3)
    assert [r["config"] for r in bill["rows"]] == [2, 3, 2]
    assert (bill["cost"], bill["repeat"]) == (190, 71)
    assert log.bill(batches, 3, 189)["cost"] == 117
    assert not log.bill(batches, 3, 116)["rows"]
    with pytest.raises(ValueError, match="Cache"):
        log.bill(batches * 2, 6)
    with pytest.raises(ValueError, match="exceeds"):
        log.bill(batches, 2)
    with pytest.raises(ValueError, match="session"):
        Ledger.restore(log.snapshot(), **dict(key, session="other"))


def test_controls_and_invalid_times_cannot_enter_bill():
    from benchmarks.noisy.ledger import Ledger

    log = Ledger("test", 0, "validation", 1)
    attempt = log.reserve(1, "check")
    with pytest.raises(ValueError, match="duration"):
        log.settle(attempt, dict(outcome(1), work=-1))
    log.settle(attempt, outcome(1))
    with pytest.raises(ValueError, match="Control"):
        log.bill([dict(attempts=[0], coordinator=0)], 2)
