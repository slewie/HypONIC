"""Whole-category neighbors on a small landscape with two minima."""

from hyponic import Study

SPACE = {"cache": ["hot", "cold"], "sizes": [(64, 64), (128, 64), (256, 256)]}


def loss(params):
    return [[2, 5, 4], [6, 3, 0]][SPACE["cache"].index(params["cache"])][
        SPACE["sizes"].index(params["sizes"])
    ]


def main():
    s = Study(
        SPACE,
        method="local",
        population_size=1,
        max_evals=6,
        seed=5,
        initial=[dict(cache="hot", sizes=(64, 64))],
    )
    s.run(loss)
    for t in s.trials:
        print(t.id, t.source, t.parents, t.params, t.value)
    for startup in ("random", "balanced"):
        for n in (10, 20):
            search = Study(
                {"x": range(5), "y": range(5)},
                method="local",
                startup=startup,
                population_size=5,
                seed=18,
                max_evals=n,
            )
            result = search.run(lambda p: (p["x"] - 3) ** 2 + (p["y"] - 1) ** 2)
            print(startup, n, result.best_value)


if __name__ == "__main__":
    main()
