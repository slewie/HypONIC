"""Post hoc decomposition of two fixed scalar penalties. No search."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.compare import single_worker
from ..model import Fold, read_rows, require
from .design import PEOPLE, layout, subjects
from .summarize import read, write


def components(fold):
    weak, strong = [fold.valid @ fold.solve(np.array([x]))[0] for x in (0.0, 0.5)]
    # Scores and labels relative to the training mean. The two components
    # sum exactly to loss(0.01) - loss(1) before rounding.
    size = (weak**2 - strong**2).sum(1)
    alignment = 2 * ((weak - strong) * (fold.actual - fold.mean)).sum(1)
    leverage = (fold.valid**2 / fold.variance).mean(1)
    return size, alignment, leverage


def decompose(archive, data):
    sample = read_rows(archive, PEOPLE)
    table = []
    for i, panel in enumerate(data["panels"]):
        groups, test = layout(i, 0)
        valid = sample.subset(test)
        fold = Fold.fit(sample.subset(subjects(groups)), valid)
        size, alignment, energy = components(fold)
        rows = panel[0]["rows"]
        for j, p in enumerate(test):
            use = valid.people == p
            a, b, c = [float(x[use].mean()) for x in (size, alignment, energy)]
            expected = rows["Center"]["full"][j] - rows["Fixed1"]["full"][j]
            require(abs(a - b - expected) < 1e-10, "Scalar decomposition")
            table.append(
                dict(
                    panel=i,
                    person=p,
                    energy=c,
                    size_drop=a,
                    alignment_drop=b,
                    gain=a - b,
                )
            )
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with single_worker():
        write(args.output, decompose(args.archive, read()))
