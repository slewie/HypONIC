import json
from dataclasses import asdict

import numpy as np
import pytest

from benchmarks.routerbench import data, policy
from benchmarks.routerbench.compare import load_frozen, write_json
from benchmarks.routerbench.replay import saved, store_choices

pytestmark = pytest.mark.integration


def test_frozen_indices_require_original_grid_and_transform(tmp_path, monkeypatch):
    write_json(tmp_path / "frozen.json", {"policy": policy.definition()})
    for key, changed in (
        ("CUTS", (*policy.CUTS[:27], 0.0875, *policy.CUTS[28:])),
        ("PENALTY", tuple(reversed(policy.PENALTY))),
        ("VOCAB", tuple(reversed(policy.VOCAB))),
        ("TRANSFORM_VERSION", policy.TRANSFORM_VERSION + 1),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(policy, key, changed)
            with pytest.raises(ValueError, match="Policy definition"):
                load_frozen(tmp_path)


def test_reference_rejects_reissued_test_labels(tmp_path, monkeypatch):
    reference = tmp_path / "reference.json"
    monkeypatch.setattr(data, "REFERENCE", reference)
    inputs = [["a"], ["b"]]
    path = tmp_path / "test.labels.jsonl"

    def issue(first):
        labels = [[key, [first, 0], [1, 2]] for (key,) in inputs]
        path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in labels))
        write_json(
            tmp_path / "manifest.json",
            {"splits": {"test": {"labels": data.digest(path.read_bytes())}}},
        )

    issue(1)
    reference.write_bytes((tmp_path / "manifest.json").read_bytes())
    assert data.read_outcomes(tmp_path, "test", inputs).correct.sum() == 2
    issue(0)
    with pytest.raises(ValueError, match="reference"):
        data.read_outcomes(tmp_path, "test", inputs)


def test_replay_checks_order_archive_and_semantics(tmp_path):
    inputs = [["a"], ["b"]]
    policies = [
        policy.Policy("strong"),
        policy.Policy("cheap"),
        policy.Policy("ridge", cut=1),
    ]
    rows = [
        dict(method=method, target="quality", policy=asdict(p))
        for method, p in zip(("strong", "cheap", "grid"), policies, strict=True)
    ]
    frozen = {"rows": rows}
    actions = np.array([[1, 1], [0, 0], [1, 0]], dtype=bool)
    curve = np.zeros((len(policy.CUTS), 2), dtype=bool)
    curve[:2] = actions[[0, 2]]
    times = np.zeros(3)
    store_choices(tmp_path, frozen, inputs, actions, curve, times)
    np.testing.assert_array_equal(saved(tmp_path, frozen, inputs)[0], actions)
    for selected, order in (({"rows": rows[::-1]}, inputs), (frozen, inputs[::-1])):
        with pytest.raises(ValueError, match="Different"):
            saved(tmp_path, selected, order)
    swapped = actions[[0, 2, 1]]
    np.savez_compressed(
        tmp_path / "choices.npz", actions=swapped, curve=curve, us=times
    )
    with pytest.raises(ValueError, match="archive"):
        saved(tmp_path, frozen, inputs)
    with pytest.raises(ValueError, match="fixed endpoint"):
        store_choices(tmp_path, frozen, inputs, swapped, curve, times)
    with pytest.raises(ValueError, match="Grid selection"):
        store_choices(tmp_path, frozen, inputs, actions, curve[:, ::-1], times)
    curve[3, 1] = True
    with pytest.raises(ValueError, match="threshold sweep"):
        store_choices(tmp_path, frozen, inputs, actions, curve, times)
