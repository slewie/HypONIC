"""Compare three batch policies on a two-basin landscape."""

from hyponic import Measurement, Study


def measure(params):
    x, y = params.values()
    return Measurement(
        min((x - 1) ** 2 + (y - 1) ** 2 + 1, (x - 6) ** 2 + (y - 5) ** 2), 2
    )


def main():
    for method in ("local", "discrete_ga", "memetic"):
        for seed in range(10):
            study = Study(
                {"x": range(8), "y": range(8)},
                method=method,
                population_size=5,
                seed=seed,
                max_evals=20,
            )
            result = study.run(measure)
            best = float("inf")
            for t in study.trials:
                best = min(best, t.value)
                if seed == 0:
                    print(t.id, t.source, t.parents, t.params, t.value, t.cost, best)
            check = measure(result.best_params)
            print(
                method,
                seed,
                "best",
                result.best_value,
                "search cost",
                sum(t.cost for t in study.trials),
                "confirmation cost",
                check.cost,
            )


if __name__ == "__main__":
    main()
