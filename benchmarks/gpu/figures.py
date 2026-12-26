"""Offline figures. All plotted values come from the verified run logs."""

import argparse
import json
from math import log10
from pathlib import Path
from statistics import median

from .analysis import summary
from .profile import BACKENDS, CASES
from .profile_report import checked
from .protocol import METHODS, SEEDS, SOURCES

COLORS = ("#206a86", "#ae5028", "#258064", "#7056a1")


def figure(title, subtitle, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="840" height="{height}" viewBox="0 0 840 {height}" role="img">',
        f"<title>{title}</title><desc>{subtitle}</desc>",
        '<rect width="100%" height="100%" fill="#f8fafc" rx="8"/>',
        '<g font-family="system-ui,sans-serif" fill="#192943" font-size="14">',
        f'<text x="26" y="34" font-size="22" font-weight="600">{title}</text>',
        f'<text x="26" y="60">{subtitle}</text>',
    ]


def label(x, y, s, color="#192943"):
    return f'<text x="{x}" y="{y}" fill="{color}">{s}</text>'


def svg(lines):
    return "\n".join(lines + ["</g>", "</svg>"]) + "\n"


def tuning(folder):
    lines = figure(
        "How often did the winner meet the 5% target?",
        "Cold selection, five seeds per method. Autotune evaluated the full grid.",
        300,
    )
    for j, scale in enumerate(SOURCES):
        _, table = summary(json.loads((folder / f"{scale}.json").read_text()), scale)
        x = 24 + 410 * j
        lines.append(label(x, 98, scale.title() + " grid"))
        for k, method in enumerate(METHODS):
            y = 135 + 41 * k
            count = sum(table["cold", method, s]["success"] for s in SEEDS)
            lines.append(label(x, y, method))
            for i in SEEDS:
                color = COLORS[k] if i < count else "#dce4ef"
                lines.append(
                    f'<rect x="{x + 100 + i * 44}" y="{y - 15}" width="39" height="19" rx="3" fill="{color}"/>'
                )
            lines.append(label(x + 332, y, f"{count}/5"))
    return svg(lines)


def population(folder):
    rows = checked(json.loads((folder / "population.json").read_text()))
    lines = figure(
        "Full search time by population and dimension",
        "Steady-state milliseconds, logarithmic scale. Points show medians, lines show the range over five seeds.",
        480,
    )
    for j, b in enumerate(BACKENDS):
        lines.append(label(179 + 170 * j, 101, "● " + b, COLORS[j]))

    def position(ms):
        return round(185 + 110 * (1 + log10(ms)), 2)

    for k in range(-1, 5):
        x = position(10**k)
        lines.append(f'<path d="M{x} 123 V438" stroke="#dce4ef"/>')
        lines.append(label(x - 8, 462, 10**k))
    for j, (o, size) in enumerate(CASES):
        y = 151 + j * 63
        lines.append(label(23, y + 5, f"{o} {size[0]}×{size[1]}"))
        for i, b in enumerate(BACKENDS):
            values = [rows[o, size, b, s]["ms"] for s in SEEDS]
            cy = y + (i - 1) * 15
            lines.append(
                f'<path d="M{position(min(values))} {cy} H{position(max(values))}" stroke="{COLORS[i]}" stroke-width="2"/>'
            )
            lines.append(
                f'<circle cx="{position(median(values))}" cy="{cy}" r="5" fill="{COLORS[i]}"/>'
            )
    return svg(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    for func in (tuning, population):
        (folder / f"{func.__name__}.svg").write_text(func(folder), encoding="utf-8")
