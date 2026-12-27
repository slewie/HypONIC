"""Fresh, counterbalanced acceptance runs. Never feed their answers back."""

import random

from . import calibrate, search
from . import scenario as s
from .observations import read, stats


def schedule(choices):
    points = {s.HAND}
    for path in choices.values():
        if not path["keep"]:
            points.add(path["choice"])
    templates = [("primary", s.BASE), ("control", s.BASE)]
    templates.extend((f"id-{point}", point) for point in sorted(points))
    for block in range(s.BLOCKS):
        group = templates.copy()
        random.Random(901 + block // 2).shuffle(group)
        if block % 2:
            group.reverse()
        for label, point in group:
            yield block, label, point


def load(directory, audit=False):
    locked = search.load(directory, audit)
    data = read(directory, "holdout", locked)
    calibrate.check_order(data, schedule(locked["choices"]))
    return locked, data


def main():
    from .live import collect, inputs

    args = inputs()
    locked = search.load(args.out, True)
    with collect(args, "holdout", locked) as session:
        for block, label, point in schedule(locked["choices"]):
            r = session.attempt(block, label, point)
            t = stats(r)
            print(
                block,
                label,
                point,
                r["status"],
                t["ok"],
                t["correct"],
                round(t["rate"], 2) if t["rate"] is not None else None,
                flush=True,
            )
        session.finish()
    load(args.out)


if __name__ == "__main__":
    main()
