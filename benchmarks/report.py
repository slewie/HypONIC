"""Rebuild the summary from the checked-in observations."""

import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path

import numpy as np

from .protocol import cases

ROOT = Path(__file__).parent


def interval(values):
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return f"{median:.4g} [{q1:.4g}, {q3:.4g}]"


def validate(row, calls):
    if row.get("status") != "complete" or row.get("failure") != "":
        raise ValueError("Cannot summarize an incomplete run")
    unique, errors, fits = (int(row[k]) for k in ("unique", "errors", "fits"))
    if not 0 < unique <= calls or not 0 <= errors < calls:
        raise ValueError("Invalid call counts")
    if len(list(filter(None, row["reasons"].split("|")))) != errors:
        raise ValueError("Inconsistent error count")
    fields = ["best", "seconds"]
    if row["task"] == "diabetes":
        # A failed objective may have stopped before all three folds.
        if not 3 * (calls - errors) + 1 <= fits <= 3 * calls + 1:
            raise ValueError("Invalid fit count")
        fields.extend(("test", "refit_seconds"))
    elif fits or row["test"] != "" or row["refit_seconds"] != "":
        raise ValueError("Unexpected model result")
    for field in fields:
        value = float(row[field])
        if not isfinite(value) or value < 0:
            raise ValueError(f"Invalid {field}")


def report(rows):
    missing = {
        (task, calls, batch, method, seed)
        for task, method, batch, seed, checkpoints in cases()
        for calls in checkpoints
    }
    groups = defaultdict(dict)
    for row in rows:
        calls = int(row["calls"])
        key = row["task"], calls, int(row["batch"]), row["method"]
        seed = int(row["seed"])
        observation = (*key, seed)
        if observation not in missing:
            raise ValueError(f"Duplicate or unexpected observation: {observation}")
        missing.remove(observation)
        validate(row, calls)
        groups[key][seed] = row
    if missing:
        raise ValueError(
            f"Missing {len(missing)} observations, including {min(missing)}"
        )

    yield "# Search results"
    yield ""
    yield "Values are medians [Q1, Q3] across seeds. Lower loss is better."
    yield "Δ is the paired loss minus TPE loss for the same batch size and seed."
    yield "Diabetes uses raw features and a fixed holdout. Δ uses test RMSE for this task."
    yield "Errors are cumulative counts summed over seeds."
    yield "See [protocol](README.md) and [individual runs](runs.csv)."
    for task in ("sphere", "rastrigin", "diabetes"):
        yield ""
        yield f"## {task.capitalize()}"
        yield ""
        yield "| Calls | Batch | Method | Seeds | Best loss | Test RMSE | Δ vs TPE | Unique | Fits | Search (ms) | Refit + test (ms) | Errors |"
        yield "|---:|---:|---|---:|---|---|---|---|---|---|---|---:|"
        for key in sorted(groups):
            name, calls, batch, method = key
            if name != task:
                continue
            group = groups[key]

            def stats(field, scale=1, group=group):
                return interval([scale * float(r[field]) for r in group.values()])

            test = task == "diabetes"
            delta = "—"
            if method not in ("tpe", "default"):
                ref = groups[task, calls, batch, "tpe"]
                if group.keys() != ref.keys():
                    raise ValueError("Mismatched paired seeds")
                field = "test" if test else "best"
                delta = interval(
                    [float(r[field]) - float(ref[s][field]) for s, r in group.items()]
                )
            cells = [
                calls,
                batch,
                method,
                len(group),
                stats("best"),
                stats("test") if test else "—",
                delta,
                stats("unique"),
                stats("fits"),
                stats("seconds", 1000),
                stats("refit_seconds", 1000) if test else "—",
                sum(int(r["errors"]) for r in group.values()),
            ]
            yield "| " + " | ".join(map(str, cells)) + " |"


def main(journal=None):
    source = journal if journal is not None else ROOT / "runs.csv"
    with source.open(newline="", encoding="utf-8") as file:
        output = "\n".join(report(csv.DictReader(file)))
    target = source.parent / "results.md"
    staged = source.with_suffix(".partial.md")
    staged.write_text(output + "\n", encoding="utf-8", newline="\n")
    if journal is not None:
        journal.replace(source.parent / "runs.csv")
    staged.replace(target)


if __name__ == "__main__":
    main()
