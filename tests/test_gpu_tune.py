import json
from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.gpu.analysis import render, summary
from benchmarks.gpu.protocol import BUDGET, METHODS, SEEDS, SOURCES
from benchmarks.gpu.tune import allowed, search

pytestmark = pytest.mark.integration
DATA = Path(__file__).parents[1] / "benchmarks" / "gpu" / "data"


@pytest.mark.parametrize("method", METHODS[:-1])
def test_search_feeds_back_legal_unique_tiles(method):
    for scale in SOURCES:
        results = []

        def evaluate(tile, origin):
            assert tile in allowed(scale) and tile not in results
            results.append(tile)
            return None if len(results) == 2 else float(tile.BM)

        search(method, scale, 2, evaluate)
        assert len(results) == BUDGET[scale]


def test_rebuild_tuning_table():
    assert render(DATA) == (DATA / "tuning.md").read_text(encoding="utf-8")
    for scale in SOURCES:
        data = json.loads((DATA / f"{scale}.json").read_text())
        for run in data["runs"]:
            for trial in run["trials"]:
                assert trial["disk_hits"] == 0
                assert trial["builds"] == (run["mode"] == "cold")
        times, rows = summary(data, scale)
        for seed in SEEDS:
            assert rows["cold", "autotune", seed]["first"] is not None
        assert None in times


def test_reject_incomplete_or_corrupt_tuning_log():
    data = json.loads((DATA / "small.json").read_text())
    for key in ("runs", "checks", "preheat"):
        with pytest.raises(ValueError):
            summary(dict(data, **{key: data[key][1:]}), "small")
    bad = deepcopy(data)
    bad["runs"][0]["trials"][0]["error"] = "oom"
    with pytest.raises(ValueError, match="failed"):
        summary(bad, "small")
    bad = deepcopy(data)
    bad["runs"][0]["winner"] = None
    with pytest.raises(ValueError, match="selection"):
        summary(bad, "small")
