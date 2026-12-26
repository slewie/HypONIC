from pathlib import Path

import pytest

from benchmarks.gpu import transfer
from benchmarks.gpu.analysis import summary
from benchmarks.gpu.provenance import load_series
from benchmarks.gpu.tune import search

pytestmark = pytest.mark.integration
DATA = Path(__file__).parents[1] / "benchmarks" / "gpu" / "data"


@pytest.mark.parametrize("method", ["random", "iwpso", "tpe"])
def test_failed_calls_consume_slots(method):
    for failures, expected in [(set(range(4)), 4), (set(range(8)), 4), ({1, 4, 5}, 8)]:
        calls = []

        def evaluate(tile, origin):
            calls.append(tile)
            return None if len(calls) - 1 in failures else 1.0

        search(method, "small", 3, evaluate)
        assert len(set(calls)) == len(calls) == expected


def fail(run):
    run["winner"] = None
    if run["method"] == "autotune":
        run["reason"] = "empty_grid"
    else:
        run["reason"] = "invalid_start"
        run["trials"] = run["trials"][:4]
    for trial in run["trials"]:
        trial.update(error="incorrect_replay", us=None)
        del trial["host_us"], trial["device_us"]


def test_failed_start_and_no_holdout_winner(monkeypatch):
    data = load_series(DATA, "source", "small")
    for run in data["runs"]:
        fail(run)
    _, table = summary(data, "small")
    assert all(
        r["first"] is None and not r["success"] and r["ms"] > 0 for r in table.values()
    )
    assert table["cold", "iwpso", 0]["failed"] == 4
    assert table["cold", "autotune", 0]["failed"] == 16
    log = load_series(DATA, "transfer", "small")
    log["carried"] = []
    fail(log["retuned"])

    def load(folder, role, scale):
        if scale == "small":
            return data if role == "source" else log
        return load_series(folder, role, scale)

    monkeypatch.setattr(transfer, "load_series", load)
    result = transfer.render(DATA)
    assert (
        "unavailable (0/5 valid)" in result
        and "No verified exhaustive winner" in result
    )
    data["runs"][0].pop("reason")
    with pytest.raises(ValueError, match="stopping"):
        summary(data, "small")


@pytest.mark.gpu
def test_native_empty_grid_never_relaunches_a_failed_tile(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("triton")
    from benchmarks.gpu.kernel import Product, inputs, isolated_kernel
    from benchmarks.gpu.tune import tune

    op = Product(*inputs((32, 32, 32), 12))
    monkeypatch.setattr(op, "measure", lambda fn: dict(error="oom", us=None))
    with isolated_kernel() as kernel:
        result = tune(op, kernel, "small", "autotune", 0, "cold")
    assert result["winner"] is None and result["reason"] == "empty_grid"
    assert len(result["trials"]) == 16
