"""Deployment and break-even costs for a fixed number of concurrent waves."""

from statistics import mean

from . import acceptance as a
from . import holdout
from . import scenario as s
from .observations import NS_PER_MS, require, ticks

DEFAULTS = ("primary", "control")
PRIMARY = "local-calls"
ORDERS = s.SIZE * s.WAVES


def window(row):
    """Elapsed milliseconds for one restart and all overlapping work."""
    if row["result"] != "ok":
        return None
    deployment = sum(ticks(row[field]) for field in ("cold_ms", "warm_ms", "stop_ms"))
    return (deployment + s.WAVES * ticks(row["wave_ms"])) / NS_PER_MS


def _windows(charge_ns, gain_ns):
    return max(1, (charge_ns + gain_ns - 1) // gain_ns) if gain_ns > 0 else None


def break_even(charge, gain):
    """First complete window that recovers the charge, or no finite payback."""
    return _windows(ticks(charge), ticks(gain))


def compare(base, candidate, charge, margin):
    require(len(base) == len(candidate) == s.BLOCKS, "Incomplete comparison")
    baseline = list(map(ticks, base))
    gains = [b - ticks(c) for b, c in zip(baseline, candidate)]
    cost = ticks(charge)
    net = [g * s.WINDOWS - cost for g in gains]
    fractions = [n / (s.WINDOWS * b) for n, b in zip(net, baseline)]
    dropped = a.leave_one_out(fractions)
    return dict(
        seconds=mean(net) / 1_000_000_000,
        average=mean(fractions),
        blocks=fractions,
        dropped=dropped,
        payback=_windows(cost * len(gains), sum(gains)),
        individual=[_windows(cost, v) for v in gains],
        switch=min(fractions) > 0
        and min(dropped) > margin
        and mean(fractions) > margin,
    )


def evaluate(locked, by):
    """Keep the original default process for every decision to stay."""
    expected = {label for _, label, _ in holdout.schedule(locked["choices"])}
    require(expected == set(by), "Incomplete acceptance settings")
    for rows in by.values():
        require(
            [r["block"] for r in rows] == list(range(s.BLOCKS)), "Incomplete comparison"
        )
    clocks = {k: list(map(window, rows)) for k, rows in by.items()}
    valid = {k for k, values in clocks.items() if None not in values}
    comparable = valid.issuperset(DEFAULTS)
    paths = dict(default=dict(choice=s.BASE, cost=0), hand=dict(choice=s.HAND, cost=0))
    paths.update(locked["choices"])
    plans = {}
    for name, path in paths.items():
        choice = path["choice"]
        retained = choice in (None, s.BASE)
        label = "primary" if retained else f"id-{choice}"
        cost = ticks(path["cost"]) / NS_PER_MS
        checks = {}
        usable = comparable if retained else label in valid
        if comparable and usable:
            for ref in DEFAULTS:
                candidate = ref if retained else label
                checks[ref] = compare(
                    clocks[ref], clocks[candidate], cost, locked["margin"]
                )
        total = (cost + s.WINDOWS * mean(clocks[label])) / 1000 if usable else None
        plans[name] = dict(
            label=label,
            charge=cost,
            total=total,
            checks=checks,
            switch=bool(checks) and all(c["switch"] for c in checks.values()),
        )
    return plans


def prices(plans, by):
    for name, plan in plans.items():
        for i, row in enumerate(by[plan["label"]]):
            duration = window(row)
            total = (
                None
                if plan["total"] is None
                else (ticks(plan["charge"]) + s.WINDOWS * ticks(duration)) / NS_PER_MS
            )
            price = dict(
                path=name,
                block=i,
                point=row["point"],
                result=row["result"],
                path_eligible=plan["total"] is not None,
                selection_ms=plan["charge"],
                window_ms=duration,
                total_ms=total,
            )
            for ref in DEFAULTS:
                check = plan["checks"].get(ref)
                price[ref + "_net_fraction"] = check["blocks"][i] if check else None
                price[ref + "_payback_windows"] = (
                    check["individual"][i] if check else None
                )
            yield price


def scenarios(plans, by, calibration_ms, holdout_data):
    """Reprice the same frozen local pick. Never select on the new totals."""
    local = plans[PRIMARY]
    if not local["checks"] or local["label"] in DEFAULTS:
        return []
    chosen = local["label"]
    selected = [
        r for r in holdout_data["runs"] if r["key"]["label"] in (*DEFAULTS, chosen)
    ]
    require(len(selected) == 3 * s.BLOCKS, "Missing validation launches")
    check_ns = sum(ticks(r["wall"]) + ticks(r["journal"]) for r in selected)
    cal = ticks(calibration_ms)
    options = [
        ("Search alone", 0),
        ("Add calibration", cal),
        (f"Calibration and {len(selected)} launches", cal + check_ns),
        ("Calibration and full acceptance", cal + ticks(holdout_data["elapsed"])),
    ]
    rows = []
    for label, extra in options:
        cost = ticks(local["charge"]) + extra
        policy = (
            local["total"] + extra / 1e9
            if local["switch"]
            else plans["default"]["total"] + cost / 1e9
        )
        row = dict(scope=label, charge=cost / 1e9, policy=policy)
        for ref in DEFAULTS:
            gains = [
                ticks(window(b)) - ticks(window(c))
                for b, c in zip(by[ref], by[chosen], strict=True)
            ]
            net = s.WINDOWS * sum(gains) - len(gains) * cost
            row[ref] = dict(
                seconds=net / len(gains) / 1e9,
                payback=_windows(cost * len(gains), sum(gains)),
            )
        rows.append(row)
    return rows


def drop_pairs(fractions):
    """Omit both blocks that share one randomized launch order."""
    require(len(fractions) == s.BLOCKS and s.BLOCKS % 2 == 0, "Incomplete order pairs")
    return [mean(fractions[:i] + fractions[i + 2 :]) for i in range(0, s.BLOCKS, 2)]
