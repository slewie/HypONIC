"""Run a bounded CPU search, reopen it and compare with async evaluation."""

import asyncio
import tempfile
from pathlib import Path

import hyponic as hp

SPACE = {"x": (-2, 2), "y": [-1, 0, 1]}
OPTIONS = dict(seed=42, max_evals=11, population_size=4)
VERSIONS = {"data": "synthetic", "model": "none", "evaluator": "quadratic-v1"}


def loss(params):
    return hp.Measurement(params["x"] ** 2 + params["y"] ** 2, cost=1)


async def request(params):
    await asyncio.sleep(0.01)
    return loss(params)


def main():
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "study.db"
        settings = dict(versions=VERSIONS, max_cost=11, cost_bound=1)
        with hp.Journal(path, **settings) as journal:
            study = hp.Study(SPACE, journal=journal, **OPTIONS)
            result = study.run(loss, backend="process", n_workers=2)
            assert result.n_evals == journal.budget.confirmed == 11

        with hp.Journal(path, **settings) as journal:
            restored = hp.Study(SPACE, journal=journal, **OPTIONS)
            assert restored.done and restored.result == result
            assert restored.trials == study.trials

    comparison = asyncio.run(hp.minimize_async(request, SPACE, n_workers=2, **OPTIONS))
    assert comparison == result
    print(result)


if __name__ == "__main__":
    main()
