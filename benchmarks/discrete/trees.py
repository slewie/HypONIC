"""Full five-fold tree sweep and interrupted finite-search replay."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

import hyponic as hp

DEPTHS = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, None]


def check(seed):
    X, y = make_classification(
        n_samples=1000, n_features=20, n_informative=5, flip_y=0.15, random_state=seed
    )
    x, _, t, _ = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    space = {"max_depth": DEPTHS}
    base = hp.HypONIC(
        DecisionTreeClassifier(random_state=seed),
        x,
        t,
        metric="accuracy",
        optimizer=hp.Random,
        cv=5,
        refit=True,
        seed=seed,
        epoch=5,
        population_size=10,
        max_evals=60,
    )
    _, best = base.optimize(space)
    scores = {
        p["max_depth"]: float(v)
        for p, v in zip(
            base.cv_results_["params"], base.cv_results_["mean_test_score"], strict=True
        )
    }

    def loss(p):
        return hp.Measurement(1 - scores[p["max_depth"]], 5)

    opts = dict(method="iwpso", seed=seed, unique=True, population_size=5, max_evals=60)
    with TemporaryDirectory() as folder:

        def journal():
            return hp.Journal(
                Path(folder) / "replay",
                versions=dict(data=str(seed), model="tree", evaluator="cv5"),
                cost_bound=5,
            )

        with journal() as j:
            s = hp.Study(space, journal=j, **opts)
            batch = s.ask(5)
            for trial in reversed(batch[1:]):
                s.tell(trial.id, loss(trial.params))
        with journal() as j:
            s = hp.Study(space, journal=j, **opts)
            s.reconcile(lambda trial: loss(trial.params))
            result = s.run(loss)
            order = [DEPTHS.index(r.params["max_depth"]) for r in s.trials]
            assert sorted(order) == list(range(11)) and result.best_value == 1 - best
            assert j.budget.confirmed + 1 == base.n_fits_ == 56
    original = hp.Study(
        space, method="iwpso", seed=seed, population_size=10, max_evals=60
    )
    original.run(loss)
    return dict(
        seed=seed,
        cv=[scores[d] for d in DEPTHS],
        unique=order,
        original=[DEPTHS.index(t.params["max_depth"]) for t in original.trials],
    )


if __name__ == "__main__":
    rows = [check(seed) for seed in range(20)]
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(rows) + "\n", encoding="utf-8", newline="\n"
    )
