from pathlib import Path
import pytest
from benchmarks.applied import audit, report
from benchmarks.applied.protocol import TASKS

pytestmark = pytest.mark.integration
DATA = Path(audit.__file__).parent / "data"


def test_short_de_runs_keep_their_own_denominator():
    panel = audit.read(TASKS[0], DATA)
    run = next(r for r in panel["runs"] if r["method"] == "DE")
    rows = run["rows"][:20]
    best = min(rows, key=lambda r: r["score"])
    run.update(
        rows=rows,
        winner=best["id"],
        best=best,
        status="converged",
        seconds=rows[-1]["elapsed"],
    )
    lines = []
    reasons, _ = report.describe(TASKS[0], panel, lines)
    assert not reasons
    short, full = [line for line in lines if line.startswith("| DE ")]
    assert "20/60, converged, checks 1/1" in short and "/1 | 10 |" in short
    assert "60/60, complete, checks 5/5" in full and "/5 | 250 |" in full


def test_failed_checks_preserve_control_results():
    panel = audit.read(TASKS[0], DATA)
    run = panel["runs"][0]
    del panel["checks"][run["method"], run["seed"]]
    run.update(best=None, status="no_start", rows=run["rows"][:10], winner=None)
    panel["checks"]["default", None].update(loss=None, error="Unavailable")
    panel["calibration"]["manual"]["score"] = None
    panel["calibration"]["manual"]["folds"][-1]["error"] = "Fit failed"
    lines = []
    reasons, samples = report.describe(TASKS[0], panel, lines)
    assert not samples
    assert any("No valid start" in r for r in reasons)
    assert any("Unavailable" in r for r in reasons)
    assert any("Fit failed" in r for r in reasons)
    assert any("manual | 1.828% | 2.083%" in s for s in lines)
    assert any("10/60, no_start, checks 0/1" in s for s in lines)
