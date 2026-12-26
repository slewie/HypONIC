"""Reconstruct the incumbent and total charges from an interrupted search."""

from pathlib import Path
from tempfile import TemporaryDirectory

from hyponic import Journal, Measurement, Study


def evaluate(params):
    return Measurement(10 - params["x"], 2, (params["x"],))


def main():
    with TemporaryDirectory() as folder:

        def run():
            return Journal(
                Path(folder) / "log",
                versions=dict(data="1", model="1", evaluator="1"),
                cost_bound=2,
            )

        def search(j):
            return Study(
                {"x": range(11)},
                method="local",
                population_size=5,
                limits=(7,),
                seed=65,
                journal=j,
            )

        with run() as journal:
            s = search(journal)
            for t in s.ask(5):
                s.tell(t.id, evaluate(t.params))
        with run() as journal:
            s = search(journal)
            result = s.run(evaluate)
            best = min(t.value for t in s.trials if t.constraints[0] <= 7)
            assert (
                result.best_value
                == best
                == min(evaluate({"x": i}).value for i in range(8))
            )
            assert sum(t.cost for t in s.trials) == journal.budget.confirmed == 22
            print(result, journal.budget)


if __name__ == "__main__":
    main()
