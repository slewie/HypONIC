"""Descriptive summaries. One observation per search, including every miss."""

from math import ceil
from statistics import mean, median

from . import protocol as p
from .evidence import DATA, read
from .results import check_scores, first, validate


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
                compiler=sum(cold["compiler_ms"]),
                startup=startup,
                adjusted=warm["time"] + startup / p.REUSE,
            )
        result[size, s["session"]] = methods
    return result


def crossover(methods):
    """Minimum full searches at cost parity against the faster warm alternative."""
    other = min(("numpy", "eager"), key=lambda k: methods[k]["full"])
    alt, compiled = methods[other], methods["compiled"]
    saving = alt["full"] - compiled["full"]
    extra = compiled["startup"] - alt["startup"]
    return other, max(1, ceil(extra / saving)) if saving > 0 else None


def load(directory=DATA):
    sessions = read(directory / "measurements.json")
    holdout = read(directory / "holdout.json")
    diagnostics = read(
        directory / ("diagnostics.json" if directory == DATA else "profile.json")
    )
    validate(sessions, diagnostics)
    check_scores(sessions, holdout)
    scores = {r["seed"]: r for panel in holdout for r in panel["rows"]}
    return sessions, holdout, diagnostics, scores
