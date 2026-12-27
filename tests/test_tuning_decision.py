"""Cross-check the small decision example against independent receipts and archives."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from examples import memory_budget
from examples import tuning_decision as demo

pytestmark = pytest.mark.integration
ROOT = Path(__file__).parents[1]
LEDGER = ROOT / "examples/decision_ledger.csv"


@pytest.fixture
def run(monkeypatch, capsys):
    def invoke(*args, error=False):
        monkeypatch.setattr(sys, "argv", ["tuning_decision", *map(str, args)])
        if error:
            with pytest.raises(SystemExit) as caught:
                demo.main()
            assert caught.value.code == 2
        else:
            demo.main()
        output = capsys.readouterr()
        if error:
            assert "deploy " not in output.out
            return output.err
        return output.out

    return invoke


def test_fixed_width_inputs_match_python_integers(capsys):
    def report(dtype):
        checks = {"A": (dtype(3000), 8), "B": (dtype(4000), 7)}
        demo.report(
            [dtype(600000)], 8, "A", "B", checks, dtype(22), dtype(10), dtype(8)
        )
        return capsys.readouterr().out.splitlines()

    reference = report(int)
    assert "deploy 2400040.000" in reference[-2]
    assert "after payment: keep" in reference[-1]
    with np.errstate(over="raise"):
        for dtype in (np.int32, np.uint64):
            assert report(dtype) == reference
        large = np.uint64(2**64 - 1)
        demo.report([1], 8, 0, 1, [(2, 8), (1, 7)], large, np.uint64(1), 0)
        text = capsys.readouterr().out
        assert f"whole search {2**64 * 1000 + 1}" in text
        assert f"deploy {2**64}.001" in text


def test_direct_report_rejects_bad_inputs_before_printing(capsys):
    checks = {"A": (3000, 8), "B": (1000, 7)}
    valid = dict(
        requests=[21],
        cap=8,
        baseline="A",
        winner="B",
        checks=checks,
        search_ms=22,
        check_ms=10,
        switch_ms=8,
    )
    for key in ("search_ms", "check_ms", "switch_ms", "cap"):
        for value in (None, -1, True, np.bool_(True), 0.1, np.inf, np.nan):
            with pytest.raises(ValueError):
                demo.report(**{**valid, key: value})
    for field in ("A", "B"):
        for bad in ((1, np.nan), (np.inf, 1), (-1, 0), (1, -1), (1,), (1, None)):
            with pytest.raises(ValueError):
                demo.report(**{**valid, "checks": {**checks, field: bad}})
    for counts in ([], None, [1, 0], [1, -2], [1.5], [True]):
        with pytest.raises(ValueError):
            demo.report(**{**valid, "requests": counts})
    with pytest.raises(ValueError, match="Missing independent check"):
        demo.report(**{**valid, "checks": {"A": checks["A"]}})
    assert capsys.readouterr().out == ""
    demo.report([1], 8, "A", "B", checks, 0, 0, 0)
    assert "whole search 1 | after payment 1" in capsys.readouterr().out


def test_paying_to_search_and_switching_after_payment_are_different(run):
    text = run("ledger", "--requests", 1, 4, 5, 20, 21)
    assert "slots 6 | evaluations 5 | check calls 2" in text
    assert "Search 22 ms | check 10 ms | paid 32 ms" in text
    assert "whole search 21 | after payment 5" in text
    for n, skip, keep, deploy, chosen, net in [
        (1, 3, 35, 41, 35, -32),
        (4, 12, 44, 44, 44, -32),
        (5, 15, 47, 45, 45, -30),
        (20, 60, 92, 60, 60, 0),
        (21, 63, 95, 61, 61, 2),
    ]:
        row, reason = text.split(f"\n{n} requests (ms) | ")[1].splitlines()[:2]
        assert row.startswith(
            f"skip {skip}.000 | keep after search {keep}.000 | deploy {deploy}.000"
        )
        assert ("saves time" in reason) == (n > 20)
        assert ("after payment: switch" in reason) == (n > 4)
        assert f"chosen total {chosen}.000 ms | net vs skip {net:+d}.000 ms" in reason
        assert f"net vs keeping {keep - chosen:+d}.000 ms" in reason
    assert "whole search 17 | after payment 1" in run("ledger", "--switch-ms", 0)


def test_checks_cannot_reselect_or_erase_paid_work(tmp_path, run):
    path = tmp_path / "input.csv"
    data = LEDGER.read_text()
    for replacement, expected in [
        ("ok,3,7,6", "No finite payback"),
        ("ok,4,7,6", "No finite payback"),
        ("ok,1,9,6", "failed verification"),
        ("failed,,,6", "failed verification"),
    ]:
        path.write_text(data.replace("8,check,B,ok,1,7,6", "8,check,B," + replacement))
        text = run("ledger", "--file", path, "--requests", 5)
        assert "selected B" in text and "paid 32 ms" in text
        assert expected in text and "after payment: switch" not in text
        assert "chosen total 47.000 ms | net vs skip -32.000 ms" in text
    assert "Payback undefined" in run("ledger", "--cap", 7)
    assert "No feasible search result" in run("ledger", "--cap", 6)
    path.write_text(
        "id,stage,config,status,latency_ms,peak_mib,charge_ms\n1,search,A,failed,,,5\n"
    )
    text = run("ledger", "--file", path)
    assert "No feasible search result" in text and "paid 5 ms" in text


def test_baseline_winner_has_no_switch_charge(capsys):
    demo.report([5], 8, "A", "A", {"A": (3000, 8)}, 22, 4, 100)
    text = capsys.readouterr().out
    assert "after payment: keep" in text and "deploy " not in text
    assert "chosen total 41.000 ms | net vs skip -26.000 ms" in text


@pytest.mark.parametrize("repeat", ["failed,,,5", "ok,1,9,5"])
def test_good_check_cannot_restore_an_excluded_baseline(tmp_path, run, repeat):
    path = tmp_path / "disqualified.csv"
    data = LEDGER.read_text().replace("7,check,A", f"9,search,A,{repeat}\n7,check,A")
    for candidate in ("ok,1,7,6", "ok,1,9,6", "failed,,,6"):
        path.write_text(data.replace("8,check,B,ok,1,7,6", "8,check,B," + candidate))
        out = run("ledger", "--file", path, "--requests", 1)
        assert "Baseline excluded" in out and "paid 37 ms" in out
        assert "keep" not in out and "net vs skip" not in out
        if candidate == "ok,1,7,6":
            assert "Payback undefined" in out and "deploy 46.000 ms" in out
        else:
            assert "No verified feasible setting" in out


def test_receipt_identity_rejects_padding_without_merging_distinct_ids(tmp_path, run):
    path = tmp_path / "ids.csv"
    original = LEDGER.read_text()
    for replacement, field in [
        ("6 ,search,B", "id"),
        ("\t6,search,B", "id"),
        ("6,search, B", "config"),
        ("6,search,B\u00a0", "config"),
    ]:
        path.write_text(
            original.replace("6,search,B", replacement, 1), encoding="utf-8"
        )
        error = run("ledger", "--file", path, error=True)
        assert f"Line 7: {field}" in error
    path.write_text(original.replace("6,search,B", "06,search,B", 1))
    out = run("ledger", "--file", path)
    assert "slots 7 | evaluations 6" in out and "paid 36 ms" in out


def test_conflicting_or_unsettled_receipts_stop_pricing(tmp_path, run):
    path = tmp_path / "receipts.csv"
    for old, new, error in [
        ("6,search,B,ok,1,7,4", "6,search,B,ok,1,7,5", "Conflicting confirmation"),
        (
            "8,check,B,ok,1,7,6",
            "8,check,B,ok,1,7,",
            "Unresolved charge for ID 8 after 26 ms",
        ),
        ("8,check,B,ok,1,7,6", "", "Missing independent check"),
        ("cached,3,8,0", "cached,3,8,1", "Cache hit"),
        ("cached,3,8,0", "cached,2,8,0", "Cache hit"),
        ("failed,,,3", "failed,,,-3", "Invalid cost"),
    ]:
        path.write_text(LEDGER.read_text().replace(old, new, 1))
        assert error in run("ledger", "--file", path, error=True)
    assert "positive request" in run("retrieval", "--requests", 0, error=True)
    assert "nonnegative" in run("ledger", "--switch-ms", -1, error=True)


def test_checks_belong_to_the_search_and_are_billed_once(tmp_path, run):
    data = LEDGER.read_text()
    path = tmp_path / "checks.csv"
    args = ("ledger", "--file", path)
    path.write_text(data + "9,check,Z,ok,1,7,100\n")
    assert "outside this search" in run(*args, error=True)
    path.write_text(data + "9,check,B,ok,1,7,100\n")
    assert "one fresh check" in run(*args, error=True)
    path.write_text(data + "8,check,B,ok,1,7,6\n")
    assert "paid 32 ms" in run(*args)
    # At 9 MiB D wins the search tie. Its check was missing at 8 MiB.
    assert "Missing independent check" in run(*args, "--cap", 9, error=True)
    path.write_text(data + "9,check,D,ok,1,9,7\n")
    out = run(*args, "--cap", 9)
    assert "selected D" in out and "Additional check B | 6 ms" in out
    assert "check 17 ms | paid 39 ms" in out
    out = run(*args, "--cap", 6)
    assert out.count("Additional check") == 3 and "paid 39 ms" in out
    assert "No feasible search result" in out
    path.write_text(data.replace("7,check,A,ok,3,8,4\n", ""))
    assert "Missing independent check" in run(*args, error=True)
    path.write_text(
        "id,stage,config,status,latency_ms,peak_mib,charge_ms\n"
        "1,search,A,ok,3,8,6\n2,check,A,ok,3,8,4\n"
    )
    out = run(*args)
    assert "check calls 1" in out and "paid 10 ms" in out
    assert "Additional check" not in out


def test_resume_keeps_the_whole_search_cost_at_new_volumes(tmp_path, run):
    path = tmp_path / "demo.sqlite"
    with memory_budget.journal(path, "default") as log:
        memory_budget.search(800, log, pause_after=7)
    args = ("memory", "--journal", path, "--cap", 800, "--requests")
    first = run(*args, 13522, 13523)
    assert "restored 7 | new evaluations 13" in first
    assert "whole search 13523" in first
    assert "net vs skip -0.832" in first and "net vs skip +3.812" in first
    resumed = run(*args, 20000)
    assert "restored 20 | new evaluations 0" in resumed
    assert "net vs skip +30083.000" in resumed
    for output in (first, resumed):
        assert "Baseline 23 | selected 11" in output and "paid 62797 ms" in output
    low = run("memory")
    assert "Baseline 23 | selected 9" in low and "Payback undefined" in low
    assert "No feasible search result" in run("memory", "--cap", 600)
    assert "persistent" in run("memory", "--journal", ":memory:", error=True)


def test_price_partial_and_full_reuse_in_separate_runs(tmp_path, run):
    path = tmp_path / "shared.sqlite"
    args = ("memory", "--journal", path, "--cap", 800, "--requests", 100, "--run-id")
    with memory_budget.journal(path, "first") as log:
        memory_budget.search(800, log, pause_after=7)
        assert log.budget.confirmed == 19927

    for name, hits, paid, avoided, first in [
        ("second", 7, 42870, 19927, 9232),
        ("first", 13, 19927, 42870, 4291),
        ("reuse", 20, 0, 62797, 1),
    ]:
        for replay in (False, True):
            output = run(*args, name)
            assert f"Pricing run {name} only" in output
            assert f"total cache hits {hits}" in output
            assert f"paid {paid} ms" in output
            assert (
                f"Cache avoided {avoided} ms | same search without cache 62797 ms"
                in output
            )
            assert f"current run {first} | after payment 1" in output
            assert "without cache | first strict saving 13523 requests" in output
            if replay:
                assert "restored 20 | new evaluations 0 | new cache hits 0" in output
        with memory_budget.journal(path, name) as log:
            assert memory_budget.make_study(800, log).done
            assert log.budget.confirmed == paid and log.budget.reserved == 0

    fee = run(*args, "reuse", "--switch-ms", 10)
    assert "current run 3 | after payment 3" in fee
    assert "without cache | first strict saving 13525 requests" in fee
    assert "net vs skip +454.400 ms" in fee


def test_unresolved_journal_prevents_pricing(tmp_path, run):
    path = tmp_path / "pending.sqlite"
    with memory_budget.journal(path, "pending") as log:
        memory_budget.make_study(800, log).ask(1)
    args = ("memory", "--cap", 800, "--journal", path, "--run-id")
    error = run(*args, "pending", error=True)
    assert "Unresolved IDs" in error and "4080 ms reserved" in error
    assert "--journal" in run("memory", "--run-id", "missing", error=True)
    assert "nonempty" in run(*args, " ", error=True)


def test_retrieval_summary_matches_all_frozen_decisions():
    from threadpoolctl import threadpool_limits

    from benchmarks.noisy.analysis import evaluate, read_series
    from benchmarks.noisy.workload import BASE

    with threadpool_limits(limits=1):
        _, pairs = read_series(ROOT / "benchmarks/noisy/evaluation", "evaluation")
        paths = [
            r
            for r in evaluate(pairs)
            if r["mode"] == "calls" and r["rule"] == "ordinary"
        ]
    assert {r["method"] for r in paths} == demo.RETRIEVAL.keys() - {"skip"}
    for method in {r["method"] for r in paths}:
        group = [r for r in paths if r["method"] == method]
        slots = 36 if method == "grid" else 20
        assert all(
            r["confirmed"] and r["attempts"] == r["unique"] == slots for r in group
        )
        assert len(group) == (28 if method == "grid" else 84)
        assert demo.RETRIEVAL[method] == (
            sum(r["cost"] for r in group),
            sum(r["service"] for r in group),
            Counter(r["winner"] for r in group),
        )
        assert sum(r["baseline"] for r in group) * 28 == demo.RETRIEVAL["skip"][
            1
        ] * len(group)
    assert demo.RETRIEVAL["skip"] == (0, 52_026_600, {BASE: 28})


def test_retrieval_compares_equal_budgets_unless_grid_requested(run):
    output = run("retrieval", "--requests", 80, 81, 250, 567, 568, 1000)
    assert "grid" not in output
    for n, method in [
        (80, "skip"),
        (81, "local"),
        (250, "local"),
        (567, "local"),
        (568, "tpe"),
        (1000, "tpe"),
    ]:
        assert f"{n} requests | lowest mean total: {method}" in output
    with_grid = run("retrieval", "--grid", "--requests", 432, 433)
    assert "grid | slots = evaluations 36" in with_grid
    assert "432 requests | lowest mean total: local" in with_grid
    assert "433 requests | lowest mean total: grid" in with_grid
