"""Plot time to observed throughput alongside independent confirmation."""

import argparse
from pathlib import Path
from statistics import median

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from . import environment, report
from . import experiment as exp

STYLES = {
    "random": ("Random", "#087e76", "solid"),
    "tpe": ("Optuna TPE", "#b45309", "dashed"),
    "iwpso": ("IWPSO", "#5346a5", "dashdot"),
}


def trajectory(runs, horizon):
    """Only show a median once every seed has seen a feasible setting."""
    times = {r["elapsed_s"] for run in runs for r in run if r["elapsed_s"] <= horizon}
    points = []
    for t in sorted(times | {horizon}):
        best = [
            max(
                (r["tg"] for r in run if r["elapsed_s"] <= t and r["status"] == "ok"),
                default=None,
            )
            for run in runs
        ]
        if None not in best:
            points.append((t, median(best)))
    return points


def draw(rows, dest, machine=None):
    info = machine or environment.machine()
    cases, checks = report.selection(rows)
    groups = exp.groups(rows)
    horizon = min(v[-1]["elapsed_s"] for v in groups.values())
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.7), gridspec_kw={"width_ratios": [1.45, 1]}
    )
    fig.subplots_adjust(left=0.075, right=0.96, top=0.74, bottom=0.25, wspace=0.35)
    ink = "#172c40"
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=ink, labelsize=9)
        ax.set_axisbelow(True)
    left.grid(axis="y", color="#dce4ec")
    right.grid(axis="x", color="#dce4ec")
    left.set_title(
        "During search", fontsize=12, weight="bold", loc="left", color=ink, pad=14
    )
    right.set_title(
        "After 20 calls", fontsize=12, weight="bold", loc="left", color=ink, pad=14
    )
    for i, (m, (label, color, style)) in enumerate(STYLES.items()):
        runs = [groups[m, s] for s in exp.SEEDS]
        curve = trajectory(runs, horizon)
        if curve:
            x, y = zip(*curve)
            left.step(x, y, where="post", label=label, color=color, ls=style, lw=2.3)
        choices = [
            best
            for method, _, limit, _, best in cases
            if method == m and limit == exp.BUDGETS[-1]
        ]
        for j, best in enumerate(choices):
            y = 2 - i + (1 - j) * 0.20
            if best and checks[best["point"]]["ok"]:
                stats = checks[best["point"]]
                right.plot(
                    [stats["tg_low"], stats["tg_high"]],
                    [y, y],
                    color=color,
                    lw=1.5,
                    alpha=0.65,
                )
                right.scatter(
                    stats["tg"],
                    y,
                    s=45,
                    color=color,
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=4,
                )
            else:
                right.text(
                    0.01,
                    y,
                    "ineligible",
                    transform=right.get_yaxis_transform(),
                    fontsize=8,
                    color=color,
                    va="center",
                )
    if checks[-1]["ok"]:
        right.axvline(checks[-1]["tg"], color=ink, ls=":", lw=1.6)
    left.set_xlim(0, horizon)
    left.xaxis.set_major_locator(MaxNLocator(6))
    left.set_ylabel("Best observed TG (tokens/s)", fontsize=10, color=ink, labelpad=9)
    left.set_xlabel("Search time per run (s)", fontsize=10, color=ink, labelpad=9)
    left.legend(
        ncol=3,
        fontsize=9,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0, -0.27),
        borderaxespad=0,
    )
    right.set_yticks([2, 1, 0], [v[0] for v in STYLES.values()])
    right.set_ylim(-0.5, 2.5)
    right.set_xlabel("Confirmed TG (tokens/s)", fontsize=10, color=ink, labelpad=9)
    right.xaxis.set_major_locator(MaxNLocator(5))
    fig.text(
        0.075,
        0.916,
        f"Tuning Qwen2.5-0.5B on a single {info['gpu']}",
        fontsize=16,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.075,
        0.855,
        f"PP256 and TG64   /   {info['build']}   /   {info['backend']}   /   Three seeds per method",
        fontsize=10,
        color="#50657b",
    )
    fig.text(
        0.60,
        0.075,
        "Dots show per-seed medians. Lines show repeat ranges.",
        fontsize=8.5,
        color=ink,
    )
    if checks[-1]["ok"]:
        fig.text(
            0.60,
            0.035,
            f"Dotted line marks the default ({checks[-1]['tg']:.1f} tokens/s).",
            fontsize=8.5,
            color=ink,
        )
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "hyponic-llama"}):
        fig.savefig(dest, metadata={"Date": None})
    plt.close(fig)
    svg = dest.read_text(encoding="utf-8")
    dest.write_text(
        "\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=report.ROOT)
    folder = parser.parse_args().directory
    draw(
        report.read_csv(folder / "short.csv"),
        folder / "time.svg",
        environment.machine(folder),
    )


if __name__ == "__main__":
    main()
