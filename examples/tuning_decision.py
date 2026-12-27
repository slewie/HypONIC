"""Price a frozen choice for one or more volumes of serial requests."""

import argparse
import csv
import sqlite3
from collections import defaultdict
from contextlib import nullcontext
from fractions import Fraction
from numbers import Integral
from pathlib import Path

from . import memory_budget


def integer(value, field, minimum=0):
    """Leave fixed-width arithmetic before adding charges or comparing times."""
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{field} must be at least {minimum}")
    return value


def volumes(requests):
    try:
        counts = [integer(n, "requests", 1) for n in requests]
    except TypeError as exc:
        raise ValueError("Provide a sequence of request counts") from exc
    if not counts:
        raise ValueError("Provide at least one request count")
    return counts


def reading(checks, key):
    try:
        value = checks[key]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Missing independent check for {key}") from exc
    if value is None:
        return None  # Explicitly failed check, distinct from a missing observation.
    try:
        latency, peak = value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected latency and peak for {key}") from exc
    return integer(latency, "latency (us)"), integer(peak, "peak (MiB)")


def milliseconds(us, signed=False):
    whole, remainder = divmod(abs(us), 1000)
    sign = "-" if us < 0 else "+" if signed else ""
    return f"{sign}{whole}.{remainder:03d}"


def outcome(n, skip, keep, deploy=None):
    """Show alternatives first, then price only the recommended action."""
    switching = deploy is not None and deploy < keep
    chosen = deploy if switching else keep
    options = f"skip {milliseconds(skip)} | keep after search {milliseconds(keep)}"
    if deploy is not None:
        options += f" | deploy {milliseconds(deploy)}"
    print(f"{n} requests (ms) | {options}")
    print(
        f"Whole search: {'saves time' if chosen < skip else 'no saving'}"
        f" | after payment: {'switch' if switching else 'keep'}"
        f" | chosen total {milliseconds(chosen)} ms"
        f" | net vs skip {milliseconds(skip - chosen, signed=True)} ms"
        f" | net vs keeping {milliseconds(keep - chosen, signed=True)} ms"
    )


def compare(requests, base, candidate, paid, switch, *, avoided=0):
    """Integer microseconds. Check feasibility before calling this function."""
    requests = volumes(requests)
    base = integer(base, "baseline latency")
    candidate = integer(candidate, "candidate latency")
    paid = integer(paid, "paid cost")
    switch = integer(switch, "switch cost")
    avoided = integer(avoided, "avoided cost")
    gain = base - candidate
    if gain > 0:
        scope = "current run" if avoided else "whole search"
        print(
            f"First strict saving (requests) | {scope} {(paid + switch) // gain + 1}"
            f" | after payment {switch // gain + 1}"
        )
        if avoided:
            print(
                f"Same trials without cache | first strict saving {(paid + avoided + switch) // gain + 1} requests"
            )
    else:
        print("No faster than baseline. No finite payback.")
    for n in requests:
        skip = n * base
        outcome(n, skip, paid + skip, paid + switch + n * candidate)


def report(
    requests,
    cap,
    baseline,
    winner,
    checks,
    search_ms,
    check_ms,
    switch_ms,
    *,
    baseline_eligible=True,
    cache_savings_ms=0,
):
    """checks maps IDs to (held-out latency in us, peak MiB) or None on failure."""
    requests = volumes(requests)
    cap = integer(cap, "cap (MiB)")
    search_ms = integer(search_ms, "search cost")
    check_ms = integer(check_ms, "check cost")
    switch_ms = integer(switch_ms, "switch cost")
    cache_savings_ms = integer(cache_savings_ms, "cache savings")
    if not isinstance(baseline_eligible, bool):
        raise ValueError("Specify baseline eligibility as a boolean")
    if winner is not None:
        if winner == baseline and not baseline_eligible:
            raise ValueError("An ineligible baseline cannot be the search winner")
        base = reading(checks, baseline)
        candidate = base if winner == baseline else reading(checks, winner)
    print(f"Baseline {baseline} | selected {winner} | cap {cap} MiB (selection only)")
    paid = search_ms + check_ms
    print(
        f"Search {search_ms} ms | check {check_ms} ms | paid {paid} ms | switch only {switch_ms} ms"
    )
    if cache_savings_ms:
        print(
            f"Cache avoided {cache_savings_ms} ms | same search without cache "
            f"{search_ms + cache_savings_ms} ms (hypothetical)"
        )
    if winner is None:
        print("No feasible search result. No switch.")
        return
    print(f"Check (us, MiB) | baseline {base} | selected {candidate}")
    if not baseline_eligible:
        print("Baseline excluded by the search observations.")
    base_ok = baseline_eligible and base is not None and base[1] <= cap
    if candidate is None or candidate[1] > cap:
        print("Selected setting failed verification. Do not deploy it.")
        if not base_ok:
            print("No verified feasible setting.")
            return
    elif not base_ok:
        if base is None:
            print("Baseline check failed.")
        elif base[1] > cap:
            print("Baseline exceeds cap.")
        print("Selection fits. Payback undefined.")
        for n in requests:
            total = (paid + switch_ms) * 1000 + n * candidate[0]
            print(f"{n} requests | deploy {milliseconds(total)} ms")
        return
    elif winner == baseline:
        print("Baseline selected. Keep it without a switch fee.")
    else:
        compare(
            requests,
            base[0],
            candidate[0],
            paid * 1000,
            switch_ms * 1000,
            avoided=cache_savings_ms * 1000,
        )
        return
    for n in requests:
        skip = n * base[0]
        outcome(n, skip, paid * 1000 + skip)


def receipts(path):
    """Read the small ledger described in docs/decision-ledger.md."""
    seen = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = [
            "id",
            "stage",
            "config",
            "status",
            "latency_ms",
            "peak_mib",
            "charge_ms",
        ]
        if reader.fieldnames != fields:
            raise ValueError(f"Expected CSV header {','.join(fields)}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed receipt on line {reader.line_num}")
            for field in ("id", "config"):
                value = row[field]
                if not value or value != value.strip():
                    raise ValueError(
                        f"Line {reader.line_num}: {field} is empty or has surrounding whitespace"
                    )
            key = row["id"]
            if key in seen:
                if row != seen[key]:
                    raise ValueError(f"Conflicting confirmation for ID {key}")
                continue
            if not row["charge_ms"].strip():
                confirmed = sum(int(t["charge_ms"]) for t in seen.values())
                raise ValueError(
                    f"Unresolved charge for ID {key} after {confirmed} ms confirmed. Reconcile before pricing."
                )
            seen[key] = row
            charge = int(row["charge_ms"])
            status = row["status"]
            if charge < 0 or status not in ("ok", "cached", "failed"):
                raise ValueError(f"Invalid cost or status for ID {key}")
            reading = None
            if status != "failed":
                reading = int(row["latency_ms"]) * 1000, int(row["peak_mib"])
                if min(reading) < 0:
                    raise ValueError(f"Negative measurement for ID {key}")
            yield row["stage"], row["config"], status, reading, charge


def eligible(rows, cap):
    return all(r is not None and r[1] <= cap for r in rows)


def select(samples, cap):
    """Rank search measurements only. Ties keep the earlier configuration."""
    scores = {
        key: Fraction(sum(r[0] for r in rows), len(rows))
        for key, rows in samples.items()
        if eligible(rows, cap)
    }
    return min(scores, key=scores.get, default=None)


def ledger(args):
    print(f"Serial ledger v1 | {args.file.name}")
    samples = defaultdict(list)
    checks = {}
    check_charges = {}
    slots = calls = search_ms = 0
    for stage, config, status, reading, charge in receipts(args.file):
        if stage == "search" and not checks:
            slots += 1
            if status == "cached":
                if charge or reading not in samples.get(config, ()):
                    raise ValueError("Cache hit must reuse a reading at zero cost")
                continue
            calls += 1
            search_ms += charge
            samples[config].append(reading)
        elif stage == "check" and status != "cached" and config not in checks:
            check_charges[config] = charge
            checks[config] = reading
        else:
            raise ValueError(
                "Expected search slots followed by one fresh check per finalist"
            )
    if not samples:
        raise ValueError("Missing search observations")
    baseline = next(iter(samples))
    winner = select(samples, args.cap)
    print(f"Search slots {slots} | evaluations {calls} | check calls {len(checks)}")
    required = {baseline, winner} if winner is not None else set()
    foreign = checks.keys() - samples.keys()
    if foreign:
        raise ValueError(
            f"Check outside this search: {sorted(foreign)}. Reconcile the ledger."
        )
    missing = required - checks.keys()
    if missing:
        raise ValueError(f"Missing independent check for {sorted(missing)}")
    # A different cap can change the finalists, but cannot undo a payment.
    for config, charge in check_charges.items():
        if config not in required:
            print(f"Additional check {config} | {charge} ms included in paid checks")
    report(
        args.requests,
        args.cap,
        baseline,
        winner,
        checks,
        search_ms,
        sum(check_charges.values()),
        args.switch_ms,
        baseline_eligible=eligible(samples[baseline], args.cap),
    )


def memory(args):
    print("SmolLM2 | benchmarks/discrete/smol.json | pg1536+24-v1")
    session = (
        memory_budget.journal(args.journal, args.run_id or "default")
        if args.journal
        else nullcontext()
    )
    with session as log:
        if log is not None and not log.db.execute("PRAGMA database_list").fetchone()[2]:
            raise ValueError("Use a persistent SQLite file")
        study = memory_budget.search(args.cap, log)
        trials = study.trials
        cached = [t for t in trials if t.status == "cached"]
        avoided = sum(
            memory_budget.SEARCH[memory_budget.GRID.index(t.params)][2] for t in cached
        )
        if log is not None:
            print(
                f"Pricing run {log.run_id} only, including restored charges | "
                f"total cache hits {len(cached)} | other runs excluded"
            )
        result = study.result
        winner = None
        if result.best_params is not None:
            winner = memory_budget.GRID.index(result.best_params)
        print(
            f"Search slots {len(trials)} | evaluations {result.n_evals} | archived checks excluded"
        )
        report(
            args.requests,
            args.cap,
            memory_budget.BASE,
            winner,
            memory_budget.CHECK,
            sum(t.cost for t in trials),
            0,
            args.switch_ms,
            # The first slot evaluates the baseline on this unique grid.
            baseline_eligible=trials[0].feasible,
            cache_savings_ms=avoided,
        )


# Sum of search ns, sum of held-out ns/request, counts of selected tile IDs.
# The same three starts share each block. The exhaustive path has one per block.
RETRIEVAL = {
    "skip": (0, 52_026_600, {14: 28}),
    "random": (3_475_820_800, 114_635_300, {31: 54, 21: 22, 20: 5, 30: 2, 26: 1}),
    "local": (3_530_872_400, 112_317_500, {32: 45, 22: 16, 31: 12, 28: 11}),
    "tpe": (6_701_946_300, 106_730_700, {32: 66, 31: 18}),
    "grid": (1_983_287_000, 35_576_900, {32: 22, 31: 6}),
}


def retrieval(args):
    print(
        "CPU retrieval | benchmarks/noisy/evaluation v1 | 28 blocks | ordinary selection"
    )
    print(
        "Baseline 14 | mean search includes coordination | checks excluded | switch 0 ms"
    )
    lines = {}
    for method, (cost, rate, ids) in RETRIEVAL.items():
        if method == "grid" and not args.grid:
            continue
        paths = sum(ids.values())
        slots = {"skip": 0, "grid": 36}.get(method, 20)
        lines[method] = Fraction(cost, paths), Fraction(rate, paths)
        print(
            f"{method} | slots = evaluations {slots} | search {cost / paths / 1e6:.3f} ms"
            f" | selected ID counts {ids}"
        )
    for n in args.requests:
        totals = {m: cost + n * rate for m, (cost, rate) in lines.items()}
        best = min(totals, key=totals.get)
        table = " | ".join(f"{m} {float(t / 10**6):.3f}" for m, t in totals.items())
        print(f"{n} requests | lowest mean total: {best} | ms: {table}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    for run, cap, volumes in (
        (ledger, 8, [5, 20, 21]),
        (memory, 737, [20000]),
        (retrieval, None, [50, 250, 1000]),
    ):
        mode = modes.add_parser(run.__name__)
        mode.set_defaults(run=run)
        mode.add_argument("--requests", nargs="+", type=int, default=volumes)
        if cap is not None:
            mode.add_argument(
                "--cap", type=int, default=cap, help="selection cap in MiB"
            )
            mode.add_argument(
                "--switch-ms", type=int, default=8 if run is ledger else 0
            )
        if run is ledger:
            mode.add_argument(
                "--file",
                type=Path,
                default=Path(__file__).with_name("decision_ledger.csv"),
            )
        elif run is memory:
            mode.add_argument(
                "--journal", help="create or resume a memory_budget journal"
            )
            mode.add_argument("--run-id", help="SQLite run to price (default: default)")
        else:
            mode.add_argument(
                "--grid", action="store_true", help="also allow 36 evaluations"
            )
    args = parser.parse_args()
    if min(args.requests) < 1:
        parser.error("Use positive request counts")
    if args.run is not retrieval and min(args.cap, args.switch_ms) < 0:
        parser.error("Use nonnegative memory and switch costs")
    if args.run is memory and args.journal is not None and not args.journal.strip():
        parser.error("Use a persistent SQLite file")
    if args.run is memory and args.run_id is not None:
        if not args.journal or not args.run_id.strip():
            parser.error("A nonempty --run-id requires --journal")
    try:
        args.run(args)
    except (
        OSError,
        sqlite3.Error,
        csv.Error,
        ValueError,
        RuntimeError,
        OverflowError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
