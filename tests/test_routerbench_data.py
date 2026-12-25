import json
from copy import deepcopy

import pytest

from benchmarks.routerbench.contexts import related_pairs
from benchmarks.routerbench.data import columns, group_key, normalize, read_table, store

pytestmark = pytest.mark.unit


def questions():
    return [
        (
            f"id-{i}",
            "hellaswag",
            f"Which planet {name}?\nA) one\nB) two",
            [1, 0],
            [0.0, 0.000005],
        )
        for i, name in enumerate("abcdefghijklmnopqrstuvwxyz")
    ]


def test_repeated_builds_and_changed_test_labels(tmp_path):
    rows = questions()
    rows.append(("variant", "mmlu", "WHICH planet a?\nA) 2\x85here", [0, 1], [1, 2]))
    parts, stats = normalize(rows)
    assert stats["kept"] == len(rows)
    assert group_key(rows[0][2]) == group_key(rows[-1][2])
    manifest = store(parts, tmp_path)
    assert manifest == store(normalize(reversed(rows))[0], tmp_path)
    # A Unicode NEXT LINE inside a real prompt must survive a JSONL round trip.
    (tmp_path / "manifest.json").write_text(
        json.dumps({"splits": manifest}), encoding="utf-8"
    )
    for name, split in parts.items():
        assert read_table(tmp_path, name, "inputs") == [row for row, _ in split]
    test_ids = {row[0] for row, _ in parts["test"]}
    changed = deepcopy(rows)
    for key, _, _, scores, costs in changed:
        if key in test_ids:
            scores.reverse()
            costs[0] += 1
    updated = store(normalize(changed)[0], tmp_path)
    assert updated["train"] == manifest["train"]
    assert updated["validation"] == manifest["validation"]
    assert updated["test"]["inputs"] == manifest["test"]["inputs"]
    assert updated["test"]["labels"] != manifest["test"]["labels"]


def test_duplicate_ids_missing_values_and_zero_scores():
    row = questions()[0]
    parts, info = normalize([row, row, ("n", *row[1:3], [0, None], [1, 2])])
    assert info["duplicate_ids"] == info["incomplete"] == info["kept"] == 1
    assert next(item[1][1] for split in parts.values() for item in split) == [1, 0]
    with pytest.raises(ValueError, match="Conflicting"):
        normalize([row, (*row[:3], [0, 1], [1, 2])])


def test_reject_invalid_values_and_unknown_source():
    for score, cost in [(0.8, 0), (1, -1), (0, float("inf"))]:
        with pytest.raises(ValueError):
            normalize([("wrong", "mmlu", "What?", [0, score], [1, cost])])
    with pytest.raises(ValueError, match="SHA-256"):
        columns(b"other revision")


def test_context_screen_uses_full_stems_across_splits():
    passage = " ".join(f"word{i}" for i in range(40))

    def row(key, text):
        return [key, "mmlu", group_key(text), text]

    tables = {
        "train": [row("a", "One " + passage), row("b", "Two " + passage)],
        "validation": [row("c", "Unrelated?\nA) " + passage)],
        "test": [row("d", "Three " + passage)],
    }
    assert set(related_pairs(tables)) == {
        ("train", "a", "test", "d"),
        ("train", "b", "test", "d"),
    }
