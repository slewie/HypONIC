"""Reprice fixed choices from archived observations without invoking a benchmark."""

import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

import pytest

from examples import memory_budget as memory
from examples.payback import Bill, Check, account, project
from examples.payback_inputs import study_receipts
from examples.tuning_decision import RETRIEVAL

pytestmark = pytest.mark.integration
DATA = Path(__file__).parents[1] / "benchmarks"


def test_memory_search_reconciles_paid_ids_and_independent_pass():
    archive = json.loads((DATA / "discrete/smol.json").read_text())
    train, check = [
        {r["id"]: r for r in archive[phase]} for phase in ("pass0", "pass1")
    ]
    for cap, expected in [(737, 9), (800, 11)]:
        study = memory.search(cap)
        selected = memory.GRID.index(study.result.best_params)
        assert selected == expected
        ids = [memory.GRID.index(t.params) for t in study.trials]
        assert len(set(ids)) == 20
        paid = account(study_receipts(study, unit="ms"), unit="ms", switch=0).paid
        assert paid == sum(round(train[i]["cost_s"] * 1000) for i in ids)

        def reading(i):
            eligible = max(train[i]["vram"], check[i]["vram"]) <= cap
            return Check(round(check[i]["ms"][0] * 1000), "us", eligible)

        bill = Bill(unit="us", search=paid * 1000, switch=0)
        base, pick = reading(23), reading(selected)
        result = project(bill, base, pick, 13523)
        if cap == 737:
            assert result.reason == "ineligible baseline" and result.deploy is not None
            assert result.whole_from is None
        else:
            assert result.whole_from == 13523
            assert result.skip - result.deploy == 3812
            before = project(bill, base, pick, 13522)
            assert before.skip - before.deploy == -832


def test_retrieval_mean_totals_and_individual_thresholds():
    def blocks(name):
        path = DATA / "noisy/evaluation" / (name + ".jsonl")
        return [json.loads(line) for line in path.read_text().splitlines()]

    charges = defaultdict(list)
    thresholds = []
    search, validation = blocks("search"), blocks("validation")
    assert len(search) == len(validation) == 28
    for i, (train, test) in enumerate(zip(search, validation)):
        assert train["ledger"]["block"] == test["ledger"]["block"] == i
        assert train["input"] != test["input"]
        checks = defaultdict(list)
        for r in test["ledger"]["rows"]:
            if r["role"] == "check" and r["status"] == "ok" and r["peak"] <= 524288:
                checks[r["config"]].append(r["latency"])

        def rate(key):
            assert len(checks[key]) == 5
            return sorted(checks[key])[2]

        base = Check(rate(14), "ns")
        charges["skip"].append((0, base.rate, 14))

        def add(method, batches, overhead):
            slots = [j for b in batches for j in b["attempts"]]
            assert len(set(slots)) == len(slots) == (36 if method == "grid" else 20)
            rows = [train["ledger"]["rows"][j] for j in slots]
            cost = (
                overhead
                + sum(b["coordinator"] for b in batches)
                + sum(r["work"] for r in rows)
            )
            best = min(
                (r["latency"], r["config"])
                for r in rows
                if r["status"] == "ok" and r["peak"] <= 524288
            )[1]
            assert best == batches[-1]["top"][0]
            charges[method].append((cost, rate(best), best))
            if method == "local":
                row = project(
                    Bill(unit="ns", search=cost, switch=0),
                    base,
                    Check(rate(best), "ns"),
                    1000,
                )
                thresholds.append(row.whole_from)
                assert row.deploy == cost + 1000 * rate(best)

        for path in train["runs"]["paths"]:
            decision = path["decisions"]["ordinary"]
            add(
                path["method"],
                path["prefix"] + [path["tails"][decision["branch"]]],
                decision["coordinator"],
            )
        add("grid", train["runs"]["grid"], 0)

    assert len(thresholds) == 84 and None not in thresholds and median(thresholds) == 74
    assert set(charges) == set(RETRIEVAL)
    curves = {}
    for method, rows in charges.items():
        costs, rates, picks = zip(*rows)
        assert (sum(costs), sum(rates), Counter(picks)) == RETRIEVAL[method]
        curves[method] = (
            Fraction(sum(costs), len(rows)),
            Fraction(sum(rates), len(rows)),
        )
    for grid, second in [(False, 568), (True, 433)]:
        changes = []
        for n in range(1, 1001):
            totals = {
                m: c + n * r for m, (c, r) in curves.items() if grid or m != "grid"
            }
            best = min(totals, key=totals.get)
            if not changes or changes[-1][1] != best:
                changes.append((n, best))
        assert changes == [
            (1, "skip"),
            (81, "local"),
            (second, "grid" if grid else "tpe"),
        ]


def restart_decision(primary, control, margin):
    """Apply the acceptance rule once to both sets of paired savings."""

    def passes(gains):
        dropped = [mean(gains[:i] + gains[i + 1 :]) for i in range(len(gains))]
        return min(gains) > 0 and mean(gains) > margin and min(dropped) > margin

    return passes(primary) and passes(control)


def test_one_control_cannot_authorize_a_switch():
    from benchmarks.llama_cpp.payback import pricing

    bill = Bill(unit="ms", search=10, switch=0)
    margin = Fraction(81, 1000)
    locked = dict(
        choices={"local-calls": dict(choice=11, keep=False, cost=10)},
        margin=float(margin),
    )

    def windows(rates):
        return [
            dict(
                block=i,
                result="ok",
                cold_ms=0,
                warm_ms=0,
                stop_ms=0,
                wave_ms=rate / 100,
            )
            for i, rate in enumerate(rates)
        ]

    def gains(rates):
        return [Fraction(10 * r - 1010, 10 * r) for r in rates]

    for primary, control, expected in [
        ([120] * 6, [105] * 6, False),  # Only the primary comparison passes.
        ([105] * 6, [120] * 6, False),
        (
            [120] * 6,
            [109] * 5 + [140],
            False,
        ),  # Mean clears the margin until one block is dropped.
        ([120] * 6, [125] * 6, True),
    ]:
        allowed = restart_decision(gains(primary), gains(control), margin)
        by = {
            "primary": windows(primary),
            "control": windows(control),
            "id-11": windows([100] * 6),
            "id-10": windows([130] * 6),
        }
        plan = pricing.evaluate(locked, by)["local-calls"]
        assert allowed == plan["switch"] == expected
        row = project(
            bill, Check(primary[0], "ms"), Check(100, "ms"), 10, allow_switch=allowed
        )
        assert row.deploy < row.skip
        assert row.action == ("switch" if expected else "keep")


def test_restart_windows_preserve_unprofitable_blocks_and_acceptance_rule():
    root = DATA / "llama_cpp/payback/data"

    def ns(ms):
        return round(Decimal(str(ms)) * 10**6)

    search = json.loads((root / "search.json").read_text())["data"]
    runs = [r for r in search["runs"] if r["key"]["label"].startswith("local-")]
    batches = [b for b in search["batches"] if b["method"] == "local"]
    assert len(runs) == 8 and len(batches) == 4
    paid = (
        ns(search["setup"])
        + sum(ns(r["wall"]) + ns(r["journal"]) for r in runs)
        + sum(ns(b["coordinator"]) for b in batches)
    )
    choice = search["choices"]["local-calls"]
    assert choice["choice"] == 11 and paid == ns(choice["cost"])
    bill = Bill(unit="ns", search=paid, switch=0)
    with (root / "acceptance.csv").open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    assert len(samples) == 30 and all(r["result"] == "ok" for r in samples)
    # One deployment includes one startup, warmup and shutdown, and 100 waves.
    windows = {
        (int(r["block"]), r["label"]): sum(
            ns(r[k]) for k in ("cold_ms", "warm_ms", "stop_ms")
        )
        + 100 * ns(r["wave_ms"])
        for r in samples
    }
    margin = Fraction(str(search["margin"]))
    assert len(windows) == 30
    pairs = {
        label: [(windows[b, label], windows[b, "id-11"]) for b in range(6)]
        for label in ("primary", "control")
    }
    savings = {
        label: [Fraction(10 * (a - b) - paid, 10 * a) for a, b in group]
        for label, group in pairs.items()
    }
    allowed = restart_decision(savings["primary"], savings["control"], margin)
    assert not allowed
    for label, percent in (("primary", 3.60), ("control", 2.76)):
        ratios = savings[label]
        dropped = [mean(ratios[:i] + ratios[i + 1 :]) for i in range(6)]
        assert round(float(mean(ratios) * 100), 2) == percent
        assert 0 < mean(ratios) < margin and min(dropped) < margin
        # A finite threshold can still exceed the ten observed windows.
        assert sum(r <= 0 for r in ratios) == (2 if label == "primary" else 3)
        rows = [
            project(bill, Check(a, "ns"), Check(b, "ns"), 10, allow_switch=allowed)
            for a, b in pairs[label]
        ]
        expected = (
            [None, 20, 4, 4, 3, 3] if label == "primary" else [None, 3, 3, 12, 11, 3]
        )
        assert [r.whole_from for r in rows] == expected
        assert sum(r.whole_from is None for r in rows) == 1
        assert all(r.action == "keep" and r.chosen == r.skip + paid for r in rows)
        assert [Fraction(r.skip - r.deploy, r.skip) for r in rows] == ratios
        if label == "primary":
            assert [
                round(mean(getattr(r, f) for r in rows) / 1e9, 2)
                for f in ("skip", "deploy", "chosen")
            ] == [1541.60, 1483.92, 1578.54]
