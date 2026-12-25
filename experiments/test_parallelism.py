"""Measure serial objective time under both accepted IWPSO mode settings."""

from time import perf_counter

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.tree import DecisionTreeRegressor

from hyponic import HypONIC


def run(mode, X, y):
    search = HypONIC(
        DecisionTreeRegressor(random_state=0),
        X,
        y,
        metric="mse",
        mode=mode,
        n_workers=4,
        population_size=8,
        max_evals=32,
        seed=42,
        cv=3,
    )
    start = perf_counter()
    _, score = search.optimize(
        {"max_depth": range(1, 21), "max_features": [None, "sqrt"]}
    )
    elapsed = perf_counter() - start
    calls = len(search.cv_results_["params"])
    assert calls == search.optimizer.n_evals == 32
    assert search.n_fits_ == 3 * calls
    print(
        f"{mode}: {elapsed:.3f}s for {calls} candidates, {search.n_fits_} fits, MSE {score:.3f}"
    )
    return search.cv_results_


if __name__ == "__main__":
    X, y = load_diabetes(return_X_y=True)
    print("Both modes evaluate candidates sequentially.")
    single = run("single", X, y)
    threaded = run("multithread", X, y)
    assert single["params"] == threaded["params"]
    np.testing.assert_allclose(single["mean_test_score"], threaded["mean_test_score"])
