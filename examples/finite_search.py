"""Count replacements, charged calls and cache hits on a finite grid."""

from pathlib import Path
from tempfile import TemporaryDirectory

from hyponic import Journal, Measurement, Study
from hyponic.journal import encode


def main():
    with TemporaryDirectory() as folder:
        for run in ("cold", "warm"):
            with Journal(
                Path(folder) / "trials.db",
                versions=dict(data="1", model="1", evaluator="1"),
                run_id=run,
                deterministic=True,
                cost_bound=2,
            ) as journal:
                study = Study(
                    {"x": [1, 2], "y": [0, 1, 2]},
                    method="ga",
                    population_size=4,
                    initial=[{"x": 1, "y": 0}] * 3,
                    unique=True,
                    seed=4,
                    max_evals=10,
                    journal=journal,
                )
                for t in study.ask():
                    study.tell(t.id, Measurement(sum(t.params.values()), 2))
                if not study.done:
                    for t in study.ask(repeat=True):
                        study.tell(t.id, Measurement(sum(t.params.values()), 2))
                result = study.run(lambda p: Measurement(sum(p.values()), 2))
                rows = study.trials
                print(
                    run,
                    dict(
                        slots=len(rows),
                        replaced=sum(t.source == "duplicate" for t in rows),
                        distinct=len({encode(t.params) for t in rows}),
                        calls=result.n_evals,
                        repeats=sum(t.repeat for t in rows),
                        cache=sum(t.status == "cached" for t in rows),
                        spent=journal.budget.confirmed,
                    ),
                )


if __name__ == "__main__":
    main()
