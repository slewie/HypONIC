"""Offline synthetic routing example. Run python -m examples.routerbench."""

import numpy as np

import hyponic as hp
from benchmarks.routerbench.policy import SPACE, Router, Validation, decode
from benchmarks.routerbench.protocol import Outcomes


def sample(topic):
    # The cheap endpoint handles lookups. Only the strong one handles proofs.
    prompts = [f"{task} {topic} {i}" for i in range(6) for task in ("lookup", "proof")]
    labels = Outcomes(np.array([[1, 1], [0, 1]] * 6), np.array([[1, 5]] * 12))
    return prompts, labels


def main():
    router = Router(*sample("algebra"))
    validation = Validation.prepare(router, *sample("geometry"))
    study = hp.Study(SPACE, method="iwpso", seed=7, max_evals=20, population_size=10)
    best = study.run(validation)
    prompts, test = sample("physics")
    choices = router.decide(prompts, decode(best.best_params))
    score = test.score(choices)
    baseline = test.score(np.ones(len(prompts), dtype=bool))
    print("Synthetic data, arbitrary cost units")
    print(f"{best.n_evals} validation proposals, {len(prompts)} held-out questions")
    print(f"Always strong  {baseline.hits} correct, cost {baseline.cost}")
    print(f"IWPSO router   {score.hits} correct, cost {score.cost}")


if __name__ == "__main__":
    main()
