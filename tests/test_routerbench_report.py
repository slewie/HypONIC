import csv
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.routerbench.compare import runs
from benchmarks.routerbench.protocol import TARGETS, Outcomes
from benchmarks.routerbench.replay import timing_batches
from benchmarks.routerbench.report import aggregate, matched_pairs
from benchmarks.routerbench.resampling import paired_intervals, seed_intervals

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "routerbench"


def test_repeated_group_samples_move_together():
    # The first group always contributes +1 and -1 together, even when drawn twice.
    paired = np.array([[1.0, 2.0], [-1.0, 2.0], [0.0, 2.0]])
    ci = paired_intervals(["x", "x", "y"], paired, draws=200)
    np.testing.assert_array_equal(ci, [[0.0, 0.0], [2.0, 2.0]])


def test_pooled_seed_means_keep_misses_and_raw_bills():
    rows = [dict(target="quality", method="random", budget=20, feasible=True)] * 2
    choices = np.array([[0, 1], [1, 1]], dtype=bool)
    outcomes = Outcomes(np.array([[0, 1], [0, 1]]), np.array([[1, 4], [1, 4]]))
    summary, _, _, scores = aggregate(rows, choices, outcomes, ["a", "b"])
    assert scores == [outcomes.score(c) for c in choices]
    result = summary["quality", "Random", 20]
    assert (
        result["accuracy"] == 75 and result["passed"] == 1 and result["val_pass"] == 2
    )
    assert result["accuracy_range"] == (50, 100)


def test_saved_runs_cover_every_validation_pair():
    with (ROOT / "selections.csv").open(encoding="utf-8") as file:
        selected = list(csv.DictReader(file))
    with (ROOT / "runs.csv").open(encoding="utf-8") as file:
        results = list(csv.DictReader(file))
    splits = json.loads((ROOT / "manifest.json").read_bytes())["splits"]
    expected = [
        (r.method, r.batch, r.seed, b, t)
        for r in runs()
        for b in r.checkpoints()
        for t in TARGETS
    ]
    for data, split in [(selected, "validation"), (results, "test")]:
        keys = [
            (
                r["method"],
                int(r["batch"]),
                int(r["seed"]),
                int(r["budget"]),
                r["target"],
            )
            for r in data
        ]
        assert keys == expected
        n = splits[split]["rows"]
        ref = next(r for r in data if r["method"] == "strong")
        for r in data:
            assert 0 <= int(r["hits"]) <= n
            assert int(r["nanodollars"]) >= 0
            if r["target"] == "quality":
                ok = int(r["hits"]) >= int(ref["hits"]) - n // 100
            else:
                ok = int(r["nanodollars"]) * 4 <= 3 * int(ref["nanodollars"])
            assert int(r["feasible"]) == ok
    for r in selected:
        assert int(r["unique"]) <= int(r["calls"]) == int(r["budget"])
        assert int(r["errors"]) == 0
    assert all(0 <= int(r["strong_calls"]) <= splits["test"]["rows"] for r in results)


def test_timing_covers_sorted_prompts_and_partial_batch():
    prompts = [
        f"{family} {i}" for family in ("arc", "hellaswag", "mmlu") for i in range(257)
    ]
    batches = timing_batches(prompts)
    assert batches == timing_batches(prompts)
    assert [len(batch) for batch in batches] == [256, 256, 256, 3]
    assert set(p.split()[0] for p in batches[0]) == {"arc", "hellaswag", "mmlu"}
    assert sorted(p for batch in batches for p in batch) == sorted(prompts)


def test_seed_sensitivity_keeps_whole_runs_and_shared_questions():
    # Across methods the seed effects match. Drawing the same run numbers
    # cancels them, but independent samples retain between-run variation.
    values = np.array([[0, 4], [4, 0], [1, 5]], dtype=float)
    pairs = np.stack((values + 2, values), axis=1)[:, None, :, :]
    groups = ["x", "x", "y"]
    paired, independent = seed_intervals(groups, pairs, draws=301)
    np.testing.assert_allclose(paired, [[2, 2]], rtol=0, atol=1e-12)
    assert independent[0, 0] < 2 < independent[0, 1]
    np.testing.assert_array_equal(
        (paired, independent), seed_intervals(groups, pairs, draws=301)
    )
    # With one indivisible group the per-question differences cancel for
    # every run. Resampling seeds separately per question would break this.
    together = seed_intervals(groups[:2], pairs[:2], draws=101)
    np.testing.assert_array_equal(together, [[[2, 2]], [[2, 2]]])


def test_comparisons_pair_every_seed_across_budgets():
    rows = [
        dict(method=r.method, batch=r.batch, seed=r.seed, target=t, budget=b)
        for r in runs()
        for b in r.checkpoints()
        for t in TARGETS
    ][::-1]
    matches = list(matched_pairs(rows))
    assert len(matches) == 6
    for _, budget, left, right in matches:
        for ix in (left, right):
            assert [rows[i]["seed"] for i in ix] == list(range(10))
            assert all(
                rows[i]["target"] == "quality" and rows[i]["budget"] == budget
                for i in ix
            )
    with pytest.raises(ValueError, match="Missing"):
        list(matched_pairs(rows[1:]))
    with pytest.raises(ValueError, match="duplicate"):
        list(matched_pairs(rows + [rows[0]]))
    rows[0]["batch"] = 3
    with pytest.raises(ValueError, match="batch"):
        list(matched_pairs(rows))
