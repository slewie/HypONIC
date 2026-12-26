"""Check sensitivity to a second timing session with all choices frozen."""

import argparse
from pathlib import Path
from statistics import median

from .analysis import references
from .protocol import HOLDOUT, METHODS, SEEDS, SLOWDOWN, SOURCES
from .provenance import frozen_selection, load_series, store_series
from .transfer import frozen


def collect(folder):
    from .kernel import Product, inputs, isolated_kernel
    from .tune import allowed, check_grid

    for name, shapes in (("source", SOURCES), ("transfer", HOLDOUT)):
        for scale, shape in shapes.items():
            frozen_selection(folder, scale)
            with isolated_kernel() as kernel:
                op = Product(*inputs(shape, 42))
                for tile in allowed(scale):
                    if op.evaluate(kernel, tile)["error"]:
                        raise RuntimeError("Repeat verification failed")
                checks = check_grid(shape, scale, kernel)
            store_series(folder / "repeat", name, checks, scale)
            print(name, scale, flush=True)


def render(folder):
    lines = [
        "# Second GPU session",
        "",
        "Freeze the original decisions and remeasure all tiles with the same",
        "verification inputs. No optimizer reruns. Each cell gives the median",
        "verified time in µs of the five cold winners and the number within",
        "5% of the fastest verified tile in this session.",
        "",
        "| Workload | torch.mm | Fastest tile | Random | IWPSO | TPE | Autotune |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("source", "transfer"):
        for scale in SOURCES:
            _, table, _, eligible = frozen(folder, scale)
            data = load_series(folder / "repeat", name, scale)
            times = references(data, eligible)
            best = min(v for i, v in times.items() if i is not None)
            cols = [name + " " + scale, f"{times[None]:.3f}", f"{best:.3f}"]
            for method in METHODS:
                ids = [table["cold", method, s]["winner"] for s in SEEDS]
                if None in ids or any(i not in times for i in ids):
                    raise ValueError("Missing or invalid frozen winner")
                winners = [times[i] for i in ids]
                count = sum(v <= SLOWDOWN * best for v in winners)
                cols.append(f"{median(winners):.3f} ({count}/5)")
            lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect(args.directory)
    (args.directory / "repeat" / "timings.md").write_text(
        render(args.directory), encoding="utf-8"
    )
