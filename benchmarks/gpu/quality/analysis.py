"""Descriptive summaries. One observation per search, including every miss."""

from fractions import Fraction
from math import ceil
from pathlib import Path
from statistics import mean, median

from . import protocol as p
from . import workload as w
from .evidence import DATA, read
from .results import check_scores, first, validate, verify_receipt


def timely(row, size):
    hit = first(row, size)
    return hit[2] if hit and hit[2] <= p.HORIZON else None


def capped(row, size):
    t = timely(row, size)
    return p.HORIZON if t is None else t


def stats(rows, size, scores):
    delivered = [r for r in rows if timely(r, size) is not None]
    return dict(
        n=len(rows),
        hits=len(delivered),
        late=sum(first(r, size) is not None for r in rows) - len(delivered),
        time=mean(capped(r, size) for r in rows),
        full=median(r["ms"] for r in rows),
        valid=mean(r["loss"] for r in rows),
        test=mean(scores[r["seed"]]["final"]["loss"] for r in rows),
        delivered=mean(scores[r["seed"]]["first"]["loss"] for r in delivered)
        if delivered
        else None,
        peak=max(r["peak"] for r in rows) / 2**20,
    )


def summary(sessions, scores):
    result = {}
    for s in sessions:
        size = s["size"]
        methods = {}
        for name in p.BACKENDS:
            cold, *runs = [r for r in s["rows"] if r["method"] == name]
            warm = stats(runs, size, scores)
            startup = max(0, cold["ms"] - warm["full"])
            methods[name] = dict(
                **warm,
                cold=cold["ms"],
                full_runs=[r["ms"] for r in runs],
                compiler=sum(cold["compiler_ms"]),
                startup=startup,
                adjusted=warm["time"] + startup / p.REUSE,
            )
        result[size, s["session"]] = methods
    return result


def leave_one_out(session, scores):
    """Preserve the cold triplet and remove all three methods together."""
    for block in sorted({r["block"] for r in session["rows"]} - {0}):
        reduced = dict(
            session, rows=[r for r in session["rows"] if r["block"] != block]
        )
        yield summary([reduced], scores)[session["size"], session["session"]]


def exact(ms):
    """Preserve decimal timer readings and nonintegral medians or means."""
    return Fraction(str(ms)) if isinstance(ms, float) else Fraction(ms)


def crossover(methods):
    """Minimum full searches at cost parity against the faster warm alternative."""
    other = min(("numpy", "eager"), key=lambda k: methods[k]["full"])
    alt, compiled = methods[other], methods["compiled"]
    saving = exact(alt["full"]) - exact(compiled["full"])
    extra = exact(compiled["startup"]) - exact(alt["startup"])
    return other, max(1, ceil(extra / saving)) if saving > 0 else None


def projection(methods, estimator):
    """Charge each alternative its own positive first-use excess exactly once."""
    costs = {}
    for name, row in methods.items():
        typical = estimator([exact(t) for t in row["full_runs"]])
        costs[name] = dict(full=typical, startup=max(0, exact(row["cold"]) - typical))
    alt, n = crossover(costs)

    def total(method):
        return costs[method]["startup"] + p.REUSE * costs[method]["full"]

    return alt, n, float((total(alt) - total("compiled")) / 1000)


def load(directory=DATA):
    directory = Path(directory)
    profiles = [
        directory / name
        for name in ("diagnostics.json", "profile.json")
        if (directory / name).is_file()
    ]
    if len(profiles) != 1:
        raise ValueError(
            f"Expected exactly one of diagnostics.json and profile.json in {directory}"
        )
    sessions = read(directory / "measurements.json")
    holdout = read(directory / "holdout.json")
    diagnostics = read(profiles[0])
    validate(sessions, diagnostics)
    check_scores(sessions, holdout)
    if sessions[0].get("series") == p.REPEAT:
        verify_receipt(directory, sessions, holdout[0]["freeze"])
    scores = {r["seed"]: r for panel in holdout for r in panel["rows"]}
    return sessions, holdout, diagnostics, scores


def comparison(size, cpu, gpu):
    """Admit a method only if all three conditions hold in the same session."""
    gain = 1 - gpu["adjusted"] / cpu["adjusted"]
    hits = gpu["hits"] - cpu["hits"]
    quality = (gpu["test"] - cpu["test"]) / (20 * w.TEST[size])
    passed = (
        gpu["adjusted"] <= (1 - p.GAIN) * cpu["adjusted"]
        and hits >= 0
        and gpu["test"] <= cpu["test"] + p.QUALITY_TOL * 20 * w.TEST[size]
    )
    return gain, hits, quality, passed


def eligible(methods):
    return [
        key
        for key in p.BACKENDS[1:]
        if all(
            comparison(
                size, methods[size, session]["numpy"], methods[size, session][key]
            )[-1]
            for size in w.SIZES
            for session in p.SESSIONS
        )
    ]
