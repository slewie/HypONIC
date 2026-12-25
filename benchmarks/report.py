"""Rebuild the summary from the checked-in observations."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent


def interval(values):
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return f"{median:.4g} [{q1:.4g}, {q3:.4g}]"


def report(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = row["task"], int(row["calls"]), int(row["batch"]), row["method"]
        if row["seed"] in groups[key]:
            raise ValueError(f"Duplicate observation for {key}")
        groups[key][row["seed"]] = row

    yield "# Search results"
    yield ""
    yield "Values are medians [Q1, Q3] across seeds. Lower loss is better."
    yield "Δ is the paired loss minus TPE loss for the same batch size and seed."
    yield "For diabetes, Δ uses test RMSE. Errors are cumulative counts summed over seeds."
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

            def stats(field, scale=1):
                return interval([scale * float(r[field]) for r in group.values()])

            test = task == "diabetes"
            delta = "—"
            if method not in ("tpe", "default"):
                ref = groups[task, calls, batch, "tpe"]
                if group.keys() != ref.keys():
                    raise ValueError("Mismatched paired seeds")
                field = "test" if test else "best"
                delta = interval([float(r[field]) - float(ref[s][field]) for s, r in group.items()])
            cells = [calls, batch, method, len(group), stats("best"), stats("test") if test else "—",
                     delta, stats("unique"), stats("fits"), stats("seconds", 1000),
                     stats("refit_seconds", 1000) if test else "—",
                     sum(int(r["errors"]) for r in group.values())]
            yield "| " + " | ".join(map(str, cells)) + " |"


def main():
    with (ROOT / "runs.csv").open(newline="", encoding="utf-8") as file:
        output = "\n".join(report(csv.DictReader(file)))
    (ROOT / "results.md").write_text(output + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
