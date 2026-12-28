from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.applied import audit, objectives as obj
from benchmarks.applied.protocol import TASKS

pytestmark = pytest.mark.integration
DATA = Path(audit.__file__).parent / "data"


def test_reassociation_before_manifest():
    task = TASKS[1]
    train, check, _, _ = obj.prepare(task)
    item = obj.choice(task, "ACO", 17, 1, task.controls()["manual"], train, check)
    result = obj.transfer(task, train, check, item)
    audit.verify_receipt(item, result)
    for k, v in (
        ("seed", 18),
        ("call_id", True),
        ("params", {}),
        ("train_id", "X"),
        ("check_id", "Y"),
    ):
        wrong = {**result, k: v}
        wrong.pop("receipt")
        with pytest.raises(ValueError, match="frozen choice"):
            audit.verify_receipt(item, dict(**wrong, receipt=obj.receipt_id(wrong)))
    other = obj.transfer(task, train, check, {**item, "params": {}, "seed": 18})
    with pytest.raises(ValueError, match="transfer result"):
        audit.verify_receipt(
            item, {**result, **{k: other[k] for k in ("loss", "total", "seconds")}}
        )
    with pytest.raises(ValueError, match="inputs"):
        obj.transfer(task, train, tuple(a[::-1] for a in check), item)


def test_refits_detect_swapped_v1_measurements():
    task = TASKS[0]
    panel = audit.read(task, DATA)
    panel["choices"] = [c for c in panel["choices"] if c["method"] == "ACO"][:3]
    assert audit.verify_transfers(task, panel) == 3
    a, b = panel["choices"][::2]
    checks = deepcopy(panel["checks"])
    checks["ACO", a["seed"]] = checks["ACO", b["seed"]]
    with pytest.raises(ValueError, match="Refit mismatch"):
        audit.verify_transfers(task, {**panel, "checks": checks})
