"""Post-review diagnostics on locked M17 decisions, outside the v1 gates."""

import json
from fractions import Fraction
from statistics import mean

from benchmarks.noisy.run import ROOT

from .archive import BUDGETS, PLAN, controls, load, outcome, restore


def first_positive(history, saving, step=1):
    """Smallest multiple of step with strictly positive net savings."""
    return (history // (saving * step) + 1) * step if saving > 0 else None


def history_summary(data):
    history = json.loads((ROOT / "development/manifest.json").read_text())[
        "validation_end_ns"
    ]
    local = [(key, row) for key, row in data if key[1] == "local"]
    summary = {"history_ns": history}
    for ref in ("0", "F"):
        bills = [(row[ref]["total"], row["V"]["total"]) for _, row in local]
        savings = [r - t for r, t in bills]
        relative = mean(Fraction(r - t, r) for r, t in bills) / mean(
            Fraction(1, r) for r, t in bills
        )
        absolute = Fraction(sum(savings), len(bills))
        summary[ref] = dict(
            decisions=len(bills),
            saved_ns=sum(savings),
            relative_margin_ns=float(relative),
            time_margin_ns=float(absolute),
            relative_uses=first_positive(history, relative),
            expected_time_uses=first_positive(history, absolute),
            balanced_time_uses=first_positive(history, absolute, 4),
        )
    high = {
        (b, s): row["0"]["total"] - row["V"]["total"]
        for (b, _, s, n), row in local
        if n == 10000
    }
    summary["at_10000"] = dict(
        covers_history=sum(x > history for x in high.values()),
        block11_seed89_net_ns=high[11, 89] - history,
    )
    return summary


def equal_calls(data):
    """Match both methods on block, seed, planned volume and call count."""
    paths = dict(data)
    for n in PLAN["requests"]:
        starts = [(b, s) for b, m, s, v in paths if m == "local" and v == n]
        for k in BUDGETS[1:]:
            for method in ("random", "tpe"):

                def totals(m):
                    return [paths[b, m, s, n][str(k)]["total"] for b, s in starts]

                ref, alt = totals("local"), totals(method)
                yield dict(
                    N=n,
                    calls=k,
                    method=method,
                    pairs=len(ref),
                    local_ns=mean(ref),
                    method_ns=mean(alt),
                    gain_vs_local=mean(
                        (r - t) / r for r, t in zip(ref, alt, strict=True)
                    ),
                )


def fit_skip(settings):
    """Reuse the development launch decision, fit one size conditional on launch."""
    pairs = load("development")
    train, checks = restore(pairs), controls(pairs)
    result = {}
    for m in PLAN["methods"]:
        volumes = [n for n in PLAN["requests"] if settings[m][str(n)]["V"] > 0]

        def loss(k):
            values = []
            for (b, method, _), path in train.items():
                if method == m:
                    for n in volumes:
                        row = outcome(path[k], checks[b], n)
                        values.append(Fraction(row["total"], row["keep"]))
            return mean(values)

        k = min(BUDGETS[1:], key=loss) if volumes else 0
        result[m] = {str(n): k if n in volumes else 0 for n in PLAN["requests"]}
    return result


def launch_summary(data, skip):
    for method in PLAN["methods"]:
        for n in [*PLAN["requests"], "all"]:
            rows = [
                (row[str(skip[m][str(v)])], row["V"])
                for (_, m, _, v), row in data
                if m == method and n in ("all", v)
            ]
            launches = sum(x["trials"] > 0 for x, y in rows)
            yield dict(
                method=method,
                N=n,
                decisions=len(rows),
                launches=launches,
                launch_rate=launches / len(rows),
                skip_calls_if_started=sum(x["trials"] for x, y in rows) / launches
                if launches
                else None,
                V_calls_if_started=sum(y["trials"] for x, y in rows) / launches
                if launches
                else None,
                V_gain=mean((x["total"] - y["total"]) / x["total"] for x, y in rows),
                saved_ns=mean(x["total"] - y["total"] for x, y in rows),
                V_losses=sum(x["total"] < y["total"] for x, y in rows),
            )
