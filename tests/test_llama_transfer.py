import pytest

from benchmarks.llama_cpp import runner, transfer

pytestmark = pytest.mark.unit


def test_payback_is_rounded_up_and_prices_both_workloads():
    default = dict(ok=True, pp=12800, tg=320)
    faster = dict(ok=True, pp=12800, tg=640)
    saving, n = transfer.payback(1.05, default, faster, runner.SHORT)
    assert saving == pytest.approx(0.1)
    assert n == 11
    # Improved generation can still lose to a large prompt regression.
    slow_prompt = dict(ok=True, pp=10000, tg=321)
    saving, n = transfer.payback(1.05, default, slow_prompt, runner.SHORT)
    assert saving < 0 and n is None
    assert transfer.payback(1.05, default, default, runner.SHORT) == (0, None)
    assert transfer.payback(1.05, default, dict(ok=False), runner.SHORT) == (None, None)


def test_transfer_only_prices_confirmed_choices(monkeypatch):
    ok = dict(ok=True, pp=12000, tg=340, cost=6)
    checks = {-1: ok, 3: dict(ok=False, cost=6), 4: ok}
    monkeypatch.setattr(
        transfer,
        "final_choices",
        lambda short: (
            [("random", 11, 40, 3), ("tpe", 29, 42, None), ("iwpso", 47, 41, 4)],
            checks,
        ),
    )
    long = [
        dict(
            phase="transfer",
            point=p,
            seed=i,
            status="ok",
            pp=12000,
            tg=340,
            ram=800,
            vram=900,
            cost_s=3,
        )
        for p in checks
        for i in range(3)
    ]
    result = transfer.transfer_report([], long)
    assert "| random | 11 | 3 | 40.00 | 6.00 | — | — | — | — |" in result
    assert "| tpe | 29 | — | 42.00 | — |" in result
    assert result.count("| No payback |") == 2
    with pytest.raises(ValueError, match="Unexpected transfer"):
        transfer.transfer_report([], long[3:])


def test_saved_transfer_report():
    root = transfer.report.ROOT
    short = transfer.report.read_csv(root / "short.csv")
    long = transfer.report.read_csv(root / "transfer.csv")
    assert transfer.transfer_report(short, long) == (root / "transfer.md").read_text(
        encoding="utf-8"
    )
    runs, _ = transfer.final_choices(short)
    assert {p for *_, p in runs if p is not None} | {-1} == {r["point"] for r in long}
