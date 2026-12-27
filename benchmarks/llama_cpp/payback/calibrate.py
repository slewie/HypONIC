"""Check default quality, deployment costs and paired noise before tuning."""

import random
from statistics import median

from . import scenario as s
from .observations import read, require, stats, ticks


def schedule():
    for block in range(3):
        points = [("primary", s.BASE), ("control", s.BASE), ("hand", s.HAND)]
        random.Random(141 + block).shuffle(points)
        for label, point in points:
            yield block, label, point


def check_order(data, expected):
    keys = [r["key"] for r in data["runs"]]
    require(
        [(r["block"], r["label"], r["point"]) for r in keys] == list(expected),
        "Wrong run order",
    )
    require(
        ticks(data["setup"])
        + sum(ticks(r["wall"]) + ticks(r["journal"]) for r in data["runs"])
        <= ticks(data["elapsed"]),
        "Impossible run durations",
    )


def summarize(data):
    check_order(data, schedule())
    gaps = []
    for block in range(3):
        base = [
            r
            for r in data["runs"]
            if r["key"]["block"] == block and r["key"]["point"] == s.BASE
        ]
        if not all(stats(r)["ok"] for r in base):
            return dict(ready=False, reason="ineligible default")
        a, b = [r["wave"]["ms"] for r in base]
        gaps.append(abs(a - b) / min(a, b))
    return dict(ready=max(gaps) <= 0.25, gaps=gaps, margin=max(0.02, median(gaps)))


def load(directory):
    data = read(directory, "calibration")
    require(data["calibration"] == summarize(data), "Calibration mismatch")
    require(data["calibration"]["ready"], "Unstable or ineligible baseline")
    return data


def main():
    from .live import collect, inputs

    with collect(inputs(), "calibration") as session:
        for block, label, point in schedule():
            r = session.attempt(block, label, point)
            print(block, label, r["status"], stats(r), flush=True)
        summary = summarize(
            dict(
                runs=session.runs,
                setup=session.setup,
                elapsed=1000 * s.LIMITS["calibration"],
            )
        )
        session.finish(calibration=summary)
        print(summary)


if __name__ == "__main__":
    main()
