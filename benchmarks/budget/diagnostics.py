"""Post-review diagnostics on locked M17 decisions, outside the v1 gates."""

import json
from fractions import Fraction
from statistics import mean

from benchmarks.noisy.run import ROOT

from .archive import BUDGETS, PLAN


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
