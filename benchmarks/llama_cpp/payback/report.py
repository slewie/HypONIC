"""Price frozen decisions on paired acceptance blocks. Offline by default."""

import argparse
from math import ceil
from pathlib import Path
from statistics import mean

from . import acceptance as a
from . import holdout, recovery, search
from . import scenario as s
from .observations import DATA, NS_PER_MS, require, ticks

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


def verdict(plans):
    primary = plans[PRIMARY]
    if plans["default"]["total"] is None:
        if not any(p["total"] is not None for p in plans.values()):
            return "No setting passed acceptance. No payback estimate."
        return "The default failed acceptance. Compare feasible costs only."
    if primary["total"] is None:
        return "Keep the default. The local selection failed acceptance."
    if primary["label"] == "primary":
        return "Keep the default. Local search retained it and incurred a search cost."
    decision = "Switch to the local pick." if primary["switch"] else "Keep the default."
    x, y = (primary["checks"][k] for k in DEFAULTS)
    return (
        f"{decision} Local search selected {primary['label']} after {s.BUDGET} attempts. "
        f"Mean net savings were {x['average']:+.2%} and {y['average']:+.2%} "
        f"against the two default processes. "
        f"The pick saved time in {sum(v > 0 for v in x['blocks'])}/{s.BLOCKS} "
        f"and {sum(v > 0 for v in y['blocks'])}/{s.BLOCKS} blocks, respectively."
    )


def decision_costs(plans):
    """Distinguish a service projection from following the acceptance rule."""
    base, local = plans["default"], plans[PRIMARY]
    if base["total"] is None:
        return "The incumbent is ineligible. Only absolute costs for feasible settings are available."
    if local["switch"]:
        action = f"Deploy {local['label']}"
        total = local["total"]
    else:
        action = "Retain the default after search"
        total = base["total"] + local["charge"] / 1000
    return (
        f"Keeping the default without a search costs {base['total']:,.2f} s. "
        f"Following the acceptance rule costs **{total:,.2f} s** ({action.lower()}). "
        f"That includes {local['charge'] / 1000:.3f} s already spent on local search. "
        "These totals exclude calibration and acceptance. The table prices deploying each "
        "eligible pick even if the switch rule rejects it."
    )


def payback_text(check):
    if not check["payback"]:
        return "none"
    n = check["payback"]
    return f"{n} ({n * ORDERS:,})"


def sensitivity(plans):
    lines = [
        "| Path | Reference | Seconds saved | Mean net | Range (%) | Drop-one (%) | Windows (orders) | Finite range | No gain |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, plan in plans.items():
        if name == "default":
            continue
        for ref, check in plan["checks"].items():
            finite = [v for v in check["individual"] if v is not None]
            limits = f"{min(finite)}–{max(finite)}" if finite else "—"
            ranges = [
                a.spread([100 * v for v in check[k]]) for k in ("blocks", "dropped")
            ]
            lines.append(
                f"| {name} | {ref} | {check['seconds']:+.2f} | {check['average']:+.2%} "
                f"| {ranges[0]} | {ranges[1]} | {payback_text(check)} | {limits} "
                f"| {s.BLOCKS - len(finite)}/{s.BLOCKS} |"
            )
    return "\n".join(lines) if len(lines) > 2 else "No eligible paired comparison."


def collection_note(directory, locked, audit=False):
    """Report one shared prefix and two paid final rounds."""
    record = recovery.verify(directory, locked, audit)
    if record is None:
        return ""
    n = record["reused_processes"]
    discarded = record["discarded"]

    def charge(rows):
        return sum(r["wall"] + r["journal"] for r in rows)

    elapsed = record["first_pass_ms"] + locked["elapsed"] - charge(locked["runs"][:n])
    require(
        locked["elapsed"] <= elapsed <= 1000 * s.LIMITS["search"],
        "Invalid recovery time",
    )
    return (
        f"Before acceptance, the flash attention log check was corrected. "
        f"The first {n} launches were retained after verification. "
        f"All final pairs were rerun. The resulting pause may affect selection. "
        f"Collection used {elapsed / 1000:.3f} s including {charge(discarded) / 1000:.3f} s "
        f"for {len(discarded)} superseded launches. Standalone costs exclude those launches."
    )


def comparison(locked):
    """Describe the information available at proposal time, including replacements."""
    starts = {}
    orders = []
    replaced = []
    for i, m, b, rows in search.rounds(locked):
        if len(orders) == i:
            orders.append([])
        orders[i].append(m)
        if i == 0:
            starts[m] = [
                f"{r['wave']['ms']:,.2f}" if r["status"] == "ok" else "failed"
                for r in rows
            ]
        if m == "tpe":
            for (raw, _), point in zip(
                b["proposal"]["tpe"], b["proposal"]["ids"], strict=True
            ):
                if raw != point:
                    replaced.append(f"{raw} → {point}")
    lines = [
        "## What the searches observed",
        "",
        f"One search per method used seed {s.SEED}. Round order was "
        + " / ".join(" → ".join(row) for row in orders)
        + ".",
        "",
        f"| Method | ID {s.BASE} wave (ms) | ID {s.HAND} wave (ms) | Calls in 18 s prefix |",
        "|---|---:|---:|---:|",
    ]
    for m in s.METHODS:
        count = len(locked["choices"][m + "-time"]["ids"])
        lines.append(f"| {m} | {starts[m][0]} | {starts[m][1]} | {count} |")
    lines.extend(
        [
            "",
            f"Optuna TPE used n_startup_trials={s.WIDTH}. Its {s.BUDGET} server evaluations "
            f"comprised {s.WIDTH} fixed starts, {s.BUDGET - s.WIDTH - len(replaced)} direct proposals "
            f"and {len(replaced)} uniform replacements of duplicates. "
            + (
                "Unsent trials were marked FAIL before dispatch ("
                + ", ".join(replaced)
                + "). "
                if replaced
                else ""
            )
            + "Each evaluated setting received its own feedback after the pair completed.",
            "",
            "The 18 s rows only replay affordable prefixes of complete pairs. They cannot "
            "guarantee a live deadline because the next pair's duration is unknown.",
        ]
    )
    if all(len(locked["choices"][m + "-time"]["ids"]) <= s.WIDTH for m in s.METHODS):
        lines.append("No adaptive proposal entered any timed prefix.")
    if locked["session"] == recovery.SERIES:
        lines.extend(
            [
                "",
                "The same default took 27.5% longer in TPE's start than in local's. "
                "Replaying TPE with either other starting pair changes its last proposals "
                "from 1 and 2 to 15 and 8. Replay stops at that divergence. The six "
                "acceptance blocks compare the selected settings from one search each.",
            ]
        )
    return "\n".join(lines)


def render(locked, by, plans, note=""):
    host = locked["host"]
    lines = [
        "# Should we tune the order extractor?",
        "",
        "**" + verdict(plans) + "**",
        "",
        f"{host['model']} on {host['gpu']}, llama.cpp {host['build']}. "
        f"Two concurrent clients, {s.WINDOWS * ORDERS:,} synthetic orders and {s.WINDOWS} restarts. "
        f"A switch requires positive net savings in every block and mean savings above "
        f"{locked['margin']:.2%} against both defaults, including after dropping any one block.",
        "",
        decision_costs(plans),
        "",
        "## Projected cost if each pick is deployed",
        "",
        "| Path | ID served | Eligible / tried | Search (s) | Mean total (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, plan in plans.items():
        path = locked["choices"].get(name)
        tried = f"{path['eligible']}/{len(path['ids'])}" if path else "—"
        if path and "exhausted" in path:
            tried += f" (budget exhausted at {path['exhausted']})"
        label = plan["label"]
        total = f"{plan['total']:.2f}" if plan["total"] is not None else "ineligible"
        lines.append(
            f"| {name} | {by[label][0]['point']} | {tried} | {plan['charge'] / 1000:.3f} | {total} |"
        )
    lines.extend(
        [
            "",
            "Each total includes one search plus ten deployments. One deployment is cold start, "
            "warm-up, 100 times the elapsed time for one concurrent wave of 32 orders, and shutdown. "
            "These projections assume a stable workload. The two clients overlap. Individual "
            "latencies are never added together. The time rows use completed pairs within 18 s. "
            "The calls rows include eight evaluations. Only local-calls is the primary comparison. "
            "Calibration and acceptance are shared experiment costs.",
            *(["", note] if note else []),
            "",
            "![Projected deployment time by block](windows.svg)",
            "",
            comparison(locked),
            "",
            "## Net time saved and break-even",
            "",
            sensitivity(plans),
            "",
            "Seconds saved use the difference of mean totals. Percentages average the six paired "
            "fractions, each divided by its own default total. The drop-one range omits one block "
            "at a time. Break-even divides the one-time search cost by the mean saving per "
            "deployment and rounds up to whole windows. The last columns show the range of "
            "finite thresholds across individual blocks and how often the deployment saves no time. "
            "A retained default uses the same process as its reference, so it only loses the search cost.",
            "",
            "## Acceptance",
            "",
            a.table(by).strip(),
            "",
            "Accuracy counts returned answers. Request errors and unobserved orders are "
            "separate. A telemetry failure preserves recorded answers and disqualifies the "
            "process. Rates are correct orders per second. Differences use the primary default within each "
            "block. A missing p95 is shown as a dash. Failed processes remain in the "
            "[process table](acceptance.csv). A setting must pass all six blocks to qualify. "
            "Both defaults must pass for relative claims.",
            "",
            "The [block costs](prices.csv) separate individual process results from full "
            "path eligibility. Ineligible paths have no projected total. Times use milliseconds. "
            "One search seed, one host and six blocks cannot establish an optimizer ranking. "
            "The two default processes measure run variation. The ranges describe observed blocks only.",
        ]
    )
    return "\n".join(lines) + "\n"


def chart(by):
    """One dot per eligible deployment, separated horizontally within each block."""
    labels = [*DEFAULTS, *sorted(set(by).difference(DEFAULTS))]
    colors = ("#174374", "#6998cd", "#a35008", "#008269", "#95365c")
    points = [[window(r) for r in by[label]] for label in labels]
    times = [value / 1000 for group in points for value in group if value is not None]
    step = max(1, ceil((max(times, default=5) - min(times, default=0)) / 25)) * 5
    low = (min(times, default=0) // step) * step
    high = max(low + step, ceil(max(times, default=5) / step) * step)

    def y(value):
        return 355 - 240 * (value - low) / (high - low)

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="418" viewBox="0 0 900 418" role="img">',
        "<title>Seconds per deployment by acceptance block</title>",
        "<desc>Cold start, warm-up, 100 concurrent waves and shutdown. Lower is faster. Gaps indicate failed checks.</desc>",
        '<rect width="900" height="418" fill="#ffffff"/>',
        '<g font-family="Arial, sans-serif" font-size="15" fill="#1e3348">',
        '<text x="35" y="34" font-size="21" font-weight="bold">Seconds per 3,200 orders</text>',
        '<text x="865" y="34" text-anchor="end">Lower is faster · excludes search · failed runs omitted</text>',
    ]
    for i in range(1 + round((high - low) / step)):
        value = low + i * step
        lines.append(f'<path d="M75 {y(value):.2f}h790" stroke="#dbe4ee"/>')
        lines.append(
            f'<text x="62" y="{y(value) + 5:.2f}" text-anchor="end">{value:.0f}</text>'
        )
    for block in range(s.BLOCKS):
        x = 140 + 132 * block
        lines.append(
            f'<text x="{x}" y="391" text-anchor="middle">Block {block + 1}</text>'
        )
    for i, (label, values) in enumerate(zip(labels, points)):
        color = colors[i % len(colors)]
        x = 70 + i * 810 // len(labels)
        lines.append(f'<circle cx="{x}" cy="73" r="6" fill="{color}"/>')
        lines.append(f'<text x="{x + 14}" y="78">{label}</text>')
        for block, value in enumerate(values):
            if value is None:
                continue
            x = (
                140
                + 132 * block
                + (i - (len(labels) - 1) / 2) * min(19, 100 / len(labels))
            )
            lines.append(
                f'<circle cx="{x}" cy="{y(value / 1000):.2f}" r="6" fill="{color}">'
                f"<title>{label}, block {block + 1}, {value / 1000:.2f} s</title></circle>"
            )
    return "\n".join([*lines, "</g></svg>", ""])


def generate(directory, out, audit=False):
    locked, data = holdout.load(directory, audit)
    rows = list(a.rows(data))
    by = a.groups(rows)
    plans = evaluate(locked, by)
    note = collection_note(directory, locked, audit)
    out.mkdir(exist_ok=True, parents=True)
    a.write_csv(out / "acceptance.csv", rows)
    a.write_csv(out / "prices.csv", list(prices(plans, by)))
    (out / "windows.svg").write_text(chart(by), encoding="utf-8", newline="\n")
    (out / "results.md").write_text(
        render(locked, by, plans, note), encoding="utf-8", newline="\n"
    )
    return verdict(plans)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--audit", action="store_true", help="Also rerun the pinned proposal engines"
    )
    args = parser.parse_args()
    try:
        print(generate(args.data, args.out, args.audit))
    except (ValueError, KeyError, TypeError, FileNotFoundError) as error:
        parser.exit(
            1, f"Insufficient or inconsistent evidence. No recommendation. {error}\n"
        )
