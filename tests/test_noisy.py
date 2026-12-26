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
