"""Second implementation from raw M9 JSONL. No project imports."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, fmean

import numpy as np

HERE = Path(__file__).parent
METHODS = ("random", "local", "tpe")
NS = (10, 100, 1000, 10000)
KS = range(0, 21, 2)

# Keep the export contract independent of the writers. Order matters for
# choices, whose fields are compared with the replayed decision tuples.
HEADERS = {
    "choices.csv": "block method seed N A reason winner",
    "winners.csv": "block method seed 0 2 4 6 8 10 12 14 16 18 20 time",
    "grid_time.csv": "block trials winner",
    "costs.csv": (
        "method N factor checks policy paths trials work coord confirmation "
        "total gain errors over failed losses"
    ),
    "contrasts.csv": (
        "method N factor checks pair gain median loo_min loo_max worst losses "
        "changed_calls changed_id failed ref_failed margin_ns"
    ),
    "equal_calls.csv": "N calls method pairs local_ns method_ns gain_vs_local",
    "launch.csv": (
        "method N decisions launches launch_rate skip_calls_if_started "
        "V_calls_if_started V_gain saved_ns V_losses"
    ),
}


def check(ok, detail):
    if not ok:
        raise ValueError(f"Independent replay mismatch: {detail}")


def read(name, directory=HERE):
    """Reject ambiguous columns and ragged records before mapping values."""
    expected = HEADERS[name].split()
    rows = []
    with (directory / name).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, [])
            check(len(header) == len(set(header)), f"{name}: duplicate header")
            check(header == expected, f"{name}: unexpected header {header!r}")
            for fields in reader:
                check(
                    len(fields) == len(header),
                    f"{name}:{reader.line_num}: expected {len(header)} fields, got {len(fields)}",
                )
                rows.append(dict(zip(header, fields, strict=True)))
        except csv.Error as exc:
            raise ValueError(f"{name}:{reader.line_num}: {exc}") from exc
    return rows


def raw(series):
    root = HERE.parent / "noisy" / series
    search, valid = [
        list(map(json.loads, (root / (name + ".jsonl")).read_text().splitlines()))
        for name in ("search", "validation")
    ]

    def good(r):
        return r["status"] == "ok" and r["peak"] <= 524288

    data = {}
    for b, (source, held) in enumerate(zip(search, valid, strict=True)):
        control = defaultdict(list)
        for r in held["ledger"]["rows"]:
            if r["role"] == "check":
                control[r["config"]].append(r)
        delays = {
            i: sorted(r["latency"] for r in group)[2]
            for i, group in control.items()
            if len(group) == 5 and all(map(good, group))
        }
        attempts = source["ledger"]["rows"]
        runs = source["runs"]
        for path in [*runs["paths"], None]:
            if path:
                key = b, path["method"], path["seed"]
                batches = path["prefix"] + [path["tails"]["new"]]
            else:
                key = b, "grid", 0
                batches = runs["grid"]
            cells = data[key] = {}
            work = coord = 0
            paid = []
            for j in range(len(batches) + 1):
                if j:
                    batch = batches[j - 1]
                    coord += batch["coordinator"]
                    if path and j == 10:
                        coord += path["decisions"]["ordinary"]["coordinator"]
                    for ref in batch["attempts"]:
                        r = attempts[ref]
                        paid.append(r)
                        work += r["work"]
                times = {r["config"]: r["latency"] for r in paid if good(r)}
                winner = min(times, key=lambda i: (times[i], i), default=None)
                entry = dict(
                    trials=len(paid),
                    winner=winner,
                    work=work,
                    coord=coord,
                    errors=sum(r["status"] != "ok" for r in paid),
                    over=sum(r["status"] == "ok" and r["peak"] > 524288 for r in paid),
                    failed=winner is not None and winner not in delays,
                    base=delays[14],
                    delay=delays.get(winner, delays[14]),
                    ratio=times[winner] / times[14] if 14 in times else None,
                    fees=[r["work"] for r in control[winner]]
                    if winner not in (14, None)
                    else [],
                )
                cells[j * 2] = entry
                if work + coord <= 55000000:
                    cells["time"] = entry
    return data


def cost(r, n, c=0):
    return r["work"] + r["coord"] + sum(r["fees"][:c]) + n * r["delay"]


def calibrate(data):
    def risk(m, k, volumes):
        return fmean(
            cost(path[k], n) / (n * path[k]["base"])
            for (_, method, _), path in data.items()
            if m == method
            for n in volumes
        )

    settings = {}
    for m in METHODS:
        settings[m] = {"F": min(KS, key=lambda k: risk(m, k, NS))}
        for n in NS:
            v = min(KS, key=lambda k: risk(m, k, [n]))
            ratios = [
                p[v]["ratio"]
                for (_, method, _), p in data.items()
                if method == m and v > 4 and p[v]["ratio"] is not None
            ]
            settings[m][str(n)] = dict(
                V=v,
                threshold=median(ratios) if ratios else None,
                calibration=len(ratios),
            )
    settings["strong"] = {}
    for n in NS:
        options = [(1, 0, 0, "keep"), (risk("grid", 36, [n]), 36, 4, "grid")]
        for i, m in enumerate(METHODS, 1):
            v = settings[m][str(n)]["V"]
            options.append((risk(m, v, [n]), v, i, m))
        settings["strong"][str(n)] = min(options)[-1]
    return settings


def select(data, settings):
    panel = {}
    decisions = []
    for (b, m, s), path in sorted(data.items()):
        if m == "grid":
            decisions.append((b, m, s, 0, 36, "grid", path[36]["winner"]))
            for n in NS:
                panel[b, m, s, n] = {"36": path[36], "time": path["time"]}
            continue
        for n in NS:
            entry = settings[m][str(n)]
            v, t = entry["V"], entry["threshold"]
            a, reason = v, "pass"
            if v > 4:
                ratio = path[4]["ratio"]
                if ratio is None or t is None:
                    reason = "missing"
                elif ratio <= t:
                    a, reason = 4, "stop"
                else:
                    reason = "continue"
            decisions.append((b, m, s, n, a, reason, path[a]["winner"]))
            row = panel[b, m, s, n] = {str(k): p for k, p in path.items()}
            row.update(
                A=path[a],
                V=path[v],
                F=path[settings[m]["F"]],
                grid=data[b, "grid", 0][36],
                oracle=min((path[k] for k in KS), key=lambda p: cost(p, n)),
                restricted=min(
                    (path[k] for k in ([4, v] if v > 4 else [v])),
                    key=lambda p: cost(p, n),
                ),
            )
            strong = settings["strong"][str(n)]
            row["strong"] = (
                row["0"]
                if strong == "keep"
                else row["grid"]
                if strong == "grid"
                else data[b, strong, s][settings[strong][str(n)]["V"]]
            )
    check(
        [[str(x) if x is not None else "" for x in d] for d in decisions]
        == [list(r.values()) for r in read("choices.csv")],
        "choices",
    )
    return panel


def expected_keys(name):
    """Enumerate the v1 design independently, using canonical CSV spellings."""
    costs = name == "costs.csv"
    for factor, calls in (("1", "0"), ("0.5", "0"), ("2", "0"), ("1", "1"), ("1", "5")):
        main = (factor, calls) == ("1", "0")
        for m in METHODS:
            if costs:
                labels = {"0", "20", "F", "V", "A", "strong"}
                if main:
                    labels.update(map(str, KS))
                    labels.update(("time", "restricted", "oracle"))
            else:
                labels = {"A/V", "V/F", "A/strong", "V/strong", "A/0", "V/0"}
                if main:
                    labels.update(
                        (
                            "F/0",
                            "A/20",
                            "V/20",
                            "A/grid",
                            "V/grid",
                            "restricted/V",
                            "oracle/V",
                            "strong/0",
                        )
                    )
            for n in NS if costs else (*NS, "all"):
                for label in labels:
                    yield m, str(n), factor, calls, label
        if costs:
            for n in NS:
                yield "grid", str(n), factor, calls, "36"
                if main:
                    yield "grid", str(n), factor, calls, "time"


def checked_table(output, name):
    table = read(name, output)
    label = "policy" if name == "costs.csv" else "pair"
    keys = [
        tuple(r[k] for k in ("method", "N", "factor", "checks", label)) for r in table
    ]
    required = set(expected_keys(name))
    check(len(keys) == len(required) and set(keys) == required, name + " design")
    return table


def verify_primary(output, panel):
    primary = json.loads((output / "primary.json").read_text())
    check(primary["pair"] == "A/V", "primary contrast")
    groups = defaultdict(list)
    for (b, m, _, n), row in panel.items():
        if m == "local":
            groups[b].append(1 - cost(row["A"], n) / cost(row["V"], n))
    effects = [fmean(groups[b]) for b in range(28)]
    indices = np.random.default_rng(17001).integers(28, size=(10000, 28))
    draws = np.array(effects)[indices].mean(axis=1)
    for key, values in (
        ("interval", np.quantile(draws, [0.025, 0.975])),
        ("blocks", effects),
    ):
        check(np.shape(primary[key]) == np.shape(values), key)
        np.testing.assert_allclose(primary[key], values, rtol=1e-10, atol=1e-14)
    return primary


def verify_history(output, panel):
    report = json.loads((output / "history.json").read_text())
    h = json.loads((HERE.parent / "noisy/development/manifest.json").read_text())[
        "validation_end_ns"
    ]
    check(report["history_ns"] == h, "development clock")
    for ref in ("0", "F"):
        totals = [
            (cost(row[ref], n), cost(row["V"], n))
            for (_, m, _, n), row in panel.items()
            if m == "local"
        ]
        saved = sum(x - y for x, y in totals)
        actual = report[ref]
        check(actual["decisions"] == len(totals) and actual["saved_ns"] == saved, ref)
        relative = math.fsum(1 - y / x for x, y in totals) / math.fsum(
            1 / x for x, y in totals
        )
        check(math.isclose(actual["relative_margin_ns"], relative, rel_tol=1e-12), ref)
        check(actual["time_margin_ns"] == saved / len(totals), ref)
        for field, step in (
            ("relative_uses", 1),
            ("expected_time_uses", 1),
            ("balanced_time_uses", 4),
        ):
            count = actual[field]
            margin = relative if field == "relative_uses" else saved / len(totals)
            check(
                count % step == 0 and (count - step) * margin <= h < count * margin,
                field,
            )
    net = {
        (b, s): cost(r["0"], n) - cost(r["V"], n) - h
        for (b, m, s, n), r in panel.items()
        if m == "local" and n == 10000
    }
    check(
        report["at_10000"]
        == dict(
            covers_history=sum(x > 0 for x in net.values()),
            block11_seed89_net_ns=net[11, 89],
        ),
        "single use",
    )


def verify_equal_calls(output, data):
    rows = read("equal_calls.csv", output)
    actual = {(int(r["N"]), int(r["calls"]), r["method"]): r for r in rows}
    keys = {(n, k, m) for n in NS for k in range(2, 21, 2) for m in ("random", "tpe")}
    check(len(actual) == len(rows) and set(actual) == keys, "equal calls design")
    for (n, k, m), r in actual.items():
        pairs = [
            (cost(p[k], n), cost(data[b, m, s][k], n))
            for (b, method, s), p in data.items()
            if method == "local"
        ]
        check(int(r["pairs"]) == len(pairs) == 84, "equal calls pairs")
        expected = dict(
            local_ns=fmean(x for x, y in pairs),
            method_ns=fmean(y for x, y in pairs),
            gain_vs_local=fmean(1 - y / x for x, y in pairs),
        )
        for key, value in expected.items():
            check(
                math.isclose(float(r[key]), value, abs_tol=1e-14, rel_tol=1e-12),
                (r, key),
            )


def verify_grid_time(data, rows):
    expected = [
        dict(
            block=str(b),
            trials=str(data[b, "grid", 0]["time"]["trials"]),
            winner=str(data[b, "grid", 0]["time"]["winner"]),
        )
        for b in range(28)
    ]
    check(rows == expected, "grid deadline")


def verify_launch(output, dev, panel, settings):
    skip = json.loads((output / "skip.json").read_text())
    rows = read("launch.csv", output)
    actual = {(r["method"], r["N"]): r for r in rows}
    keys = {(m, str(n)) for m in METHODS for n in (*NS, "all")}
    check(len(actual) == len(rows) and set(actual) == keys, "launch design")
    for m in METHODS:
        active = [n for n in NS if settings[m][str(n)]["V"]]

        def risk(k):
            return fmean(
                cost(path[k], n) / cost(path[0], n)
                for (_, method, _), path in dev.items()
                if method == m
                for n in active
            )

        budget = min(range(2, 21, 2), key=risk) if active else 0
        check(
            skip[m] == {str(n): budget if n in active else 0 for n in NS}, "skip budget"
        )
        for volume in (*NS, "all"):
            r = actual[m, str(volume)]
            group = [
                (n, p)
                for (_, method, _, n), p in panel.items()
                if method == m and volume in ("all", n)
            ]
            started = [p["V"]["trials"] for n, p in group if n in active]
            bills = [
                (cost(p[str(budget if n in active else 0)], n), cost(p["V"], n))
                for n, p in group
            ]
            expected = dict(
                decisions=len(group),
                launches=len(started),
                launch_rate=len(started) / len(group),
                skip_calls_if_started=budget if started else None,
                V_calls_if_started=fmean(started) if started else None,
                V_gain=fmean(1 - y / x for x, y in bills),
                saved_ns=fmean(x - y for x, y in bills),
                V_losses=sum(y > x for x, y in bills),
            )
            for key, value in expected.items():
                if value is None:
                    check(r[key] == "", (m, volume, key))
                else:
                    check(
                        math.isclose(
                            float(r[key]), value, abs_tol=1e-14, rel_tol=1e-12
                        ),
                        (m, volume, key),
                    )


def verify(output=HERE):
    dev = raw("development")
    settings = calibrate(dev)
    check(settings == json.loads((HERE / "settings.json").read_text()), "settings")
    data = raw("evaluation")
    verify_grid_time(data, read("grid_time.csv"))
    winners = read("winners.csv")
    keys = {(int(r["block"]), r["method"], int(r["seed"])) for r in winners}
    check(len(winners) == len(keys) == 252, "paths")
    for r in winners:
        path = data[int(r["block"]), r["method"], int(r["seed"])]
        for k in path:
            check(
                r[str(k)]
                == str(path[k]["winner"] if path[k]["winner"] is not None else ""),
                r,
            )
    panel = select(data, settings)
    primary = verify_primary(output, panel)
    verify_history(output, panel)
    verify_equal_calls(output, data)
    verify_launch(output, dev, panel, settings)
    print("history, equal-call pairs, grid deadline and launch decisions verified")
    for name in ("costs.csv", "contrasts.csv"):
        table = checked_table(output, name)
        for r in table:
            c = int(r["checks"])
            group = [
                (b, int(n * float(r["factor"])), p)
                for (b, m, s, n), p in panel.items()
                if m == r["method"] and r["N"] in ("all", str(n))
            ]
            if name == "costs.csv":
                rows = [(n, p[r["policy"]]) for _, n, p in group]
                totals = [cost(x, n, c) for n, x in rows]
                expected = dict(
                    paths=len(rows),
                    total=fmean(totals),
                    confirmation=fmean(sum(x["fees"][:c]) for n, x in rows),
                    gain=fmean(1 - cost(x, n, c) / (x["base"] * n) for n, x in rows),
                    losses=sum(cost(x, n, c) > x["base"] * n for n, x in rows),
                )
                for k in ("work", "coord", "trials", "errors", "over", "failed"):
                    expected[k] = (fmean if k in ("work", "coord", "trials") else sum)(
                        x[k] for n, x in rows
                    )
            else:
                a, z = r["pair"].split("/")
                paired = [(p[a], p[z]) for _, _, p in group]
                ref = [cost(p[z], n, c) for _, n, p in group]
                gains = [1 - cost(p[a], n, c) / y for (_, n, p), y in zip(group, ref)]
                effects = [
                    fmean(g for (j, _, _), g in zip(group, gains) if j == b)
                    for b in range(28)
                ]
                loo = [fmean(effects[:i] + effects[i + 1 :]) for i in range(28)]
                expected = dict(
                    gain=fmean(gains),
                    median=median(effects),
                    loo_min=min(loo),
                    loo_max=max(loo),
                    worst=min(gains),
                    losses=sum(g < 0 for g in gains),
                    margin_ns=fmean(gains) / fmean(1 / y for y in ref),
                    changed_calls=sum(x["trials"] != y["trials"] for x, y in paired),
                    changed_id=sum(x["winner"] != y["winner"] for x, y in paired),
                    failed=sum(x["failed"] for x, y in paired),
                    ref_failed=sum(y["failed"] for x, y in paired),
                )
                if (r["method"], r["pair"], r["N"], c, r["factor"]) == (
                    "local",
                    "A/V",
                    "all",
                    0,
                    "1",
                ):
                    for k, value in expected.items():
                        check(math.isclose(primary[k], value, abs_tol=1e-12), k)
            for k, value in expected.items():
                check(
                    math.isclose(float(r[k]), value, abs_tol=1e-12, rel_tol=1e-10),
                    (r, k, value),
                )
        print(name, len(table), "verified")


if __name__ == "__main__":
    verify()
