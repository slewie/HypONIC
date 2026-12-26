import json
from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.gpu.analysis import render, summary
from benchmarks.gpu.protocol import BUDGET, METHODS, SEEDS, SOURCES, grid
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


def test_optuna_feedback_refers_to_measured_replacements():
    from dataclasses import asdict

    from optuna.trial import TrialState

    from benchmarks.gpu.protocol import Tile

    observed = []

    def evaluate(t, origin):
        observed.append((t, origin))
        return float(len(observed))

    # A small grid and several seeds exercise actual discarded suggestions.
    repairs = 0
    for seed in SEEDS:
        observed.clear()
        history = search("tpe", "small", seed, evaluate).trials
        done = [t for t in history if t.state == TrialState.COMPLETE]
        failed = [t for t in history if t.state == TrialState.FAIL]
        assert [t.params for t in done] == [asdict(t) for t, _ in observed]
        assert [t.value for t in done] == list(range(1, 9))
        assert len(failed) == sum(o == "duplicate" for _, o in observed)
        assert all(
            t.value is None and Tile(**t.params) in allowed("small") for t in failed
        )
        repairs += len(failed)
    assert repairs > 0


def test_common_grid_control_charges_repeats():
    from benchmarks.gpu.policies import control

    for scale in SOURCES:
        costs = {i: float(i) for i, _ in enumerate(grid(scale))}
        starts = set()
        for method in METHODS[:-1]:
            for repair in (False, True):
                path = control(scale, 1, method, repair, costs)
                starts.add(tuple(path[:4]))
                assert len(path) == BUDGET[scale]
                if repair:
                    assert len(set(path)) == len(path)
        assert len(starts) == 1
