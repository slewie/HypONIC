"""Fixed search budgets shared by the runner and the results reader."""

METHODS = (("random", 1), ("iwpso", 10), ("tpe", 1), ("tpe", 10))
CHECKPOINTS = (20, 60, 200)


def cases():
    for task in ("sphere", "rastrigin"):
        for seed in range(20):
            for method, batch in METHODS:
                yield task, method, batch, seed, CHECKPOINTS
    yield "diabetes", "default", 1, 0, (1,)
    for seed in range(5):
        for method, batch in METHODS:
            yield "diabetes", method, batch, seed, (20,)
