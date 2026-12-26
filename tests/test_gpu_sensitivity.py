from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.gpu.monitor import observe
from benchmarks.gpu.provenance import load_series
from benchmarks.gpu.sensitivity import render
from benchmarks.gpu.validation import check_device, check_monitor, verify

pytestmark = pytest.mark.integration
DATA = Path(__file__).parents[1] / "benchmarks" / "gpu" / "data"


def test_rebuild_sensitivity():
    report = render(DATA)
    assert report == (DATA / "sensitivity.md").read_text(encoding="utf-8")
    assert report.count("| cold |") == report.count("| warm |") == 48
    assert "| cold | tpe | 1 | 1 | 5/5 | 0–5 | 5/5 | 3,257,451 |" in report
    assert "| cold | tpe | 2 | 1 | 5/5 | 0–5 | 5/5 | 7,872,172 |" in report


def test_references_have_positions_and_cost():
    ref = next(
        r for r in load_series(DATA, "source", "small")["checks"] if r["tile"] is None
    )
    op = SimpleNamespace(baseline=ref.copy)
    rows = [ref.copy() for _ in range(10)]
    for i, r in enumerate(rows, 1):
        observe(op, r, i, len(rows))
    assert [r["position"] for r in rows if "reference" in r] == [4, 8, 10]
    check_monitor(rows, required=True)
    rows[-1]["reference"]["first_ms"] = 100
    with pytest.raises(ValueError, match="duration"):
        verify(rows[-1], elapsed=99)
    rows[-1]["position"] = 8
    with pytest.raises(ValueError, match="order"):
        check_monitor(rows)
    rows[-1]["position"] = 10
    rows[0]["reference"] = rows[-1].pop("reference")
    with pytest.raises(ValueError, match="misplaced"):
        check_monitor(rows)
    del rows[0]["reference"]
    with pytest.raises(ValueError, match="Missing"):
        check_monitor(rows)
    check_device({"utc_ns": 1, "unavailable": "OSError"})
    with pytest.raises(ValueError, match="device state"):
        check_device(dict(utc_ns=1, temperature_c=38, sm_mhz=1250, busy_pct=101))


@pytest.mark.gpu
def test_cold_search_with_interleaved_references():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("triton")
    from benchmarks.gpu.analysis import inspect_run
    from benchmarks.gpu.kernel import Product, inputs, isolated_kernel
    from benchmarks.gpu.protocol import SOURCES, grid
    from benchmarks.gpu.tune import tune

    op = Product(*inputs(SOURCES["small"], 42))
    with isolated_kernel() as kernel:
        run = tune(op, kernel, "small", "iwpso", 0, "cold")
    check_device(run["device"])
    checks = [row["reference"] for row in run["trials"] if "reference" in row]
    assert len(checks) == 2 and all(r["us"] > 0 for r in checks)
    eligible = set(range(len(grid("small"))))
    metrics = inspect_run(run, dict.fromkeys(eligible, 1.0), eligible, "small")
    assert metrics["builds"] == metrics["calls"] == 8 and not metrics["failed"]
