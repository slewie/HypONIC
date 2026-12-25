import numpy as np
import hyponic as hp
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from hyponic import HypONIC

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("refit", [False, True])
def test_one_fresh_estimator_per_candidate_and_fold(refit):
    fits = []
    validations = []

    class Recorder(RegressorMixin, BaseEstimator):
        def __init__(self, value=0):
            self.value = value

        def fit(self, X, y):
            fits.append(self)
            self.rows = set(X[:, 0])
            return self

        def predict(self, X):
            assert self.rows.isdisjoint(X[:, 0])
            validations.append(tuple(X[:, 0]))
            return np.full(len(X), self.value)

    X = np.arange(12)[:, None]
    y = X.ravel()
    original = Recorder()
    splits = KFold(3, shuffle=True, random_state=5).split(X)
    search = HypONIC(original, X, y, cv=splits, refit=refit, max_evals=3, seed=0)
    params, score = search.optimize({"value": [1, 2, 3]})
    assert validations[:3] == validations[3:6] == validations[6:]
    assert search.n_fits_ == len(fits) == 9 + int(refit)
    assert not hasattr(original, "rows") and original.value == 0
    assert min(search.cv_results_["mean_test_score"]) == score
    assert search.cv_results_["params"][search.best_index_] == params
    model = search.get_optimized_model()
    assert model is search.get_optimized_model() is search.best_estimator_
    assert model.rows == set(y)
    assert search.n_fits_ == len(set(map(id, fits))) == 10


def test_prefitted_estimator_cannot_leak_validation_rows():
    class Memorizer(BaseEstimator):
        def __init__(self, dummy=None):
            self.dummy = dummy

        def fit(self, X, y):
            self.seen = getattr(self, "seen", set()).union(X[:, 0])
            return self

        def predict(self, X):
            return np.array([float(i in self.seen) for i in X[:, 0]])

    # All labels are zero. Only a row seen during fit gets a prediction of one.
    X = np.arange(10).reshape(-1, 1)
    original = Memorizer().fit(X, np.zeros(10))
    search = HypONIC(original, X, np.zeros(10), "mse", epoch=1, population_size=2)
    _, score = search.optimize({"dummy": [0]})
    assert score == 0.0


@pytest.mark.parametrize("dataframe", [False, True])
def test_pipeline_fold_scores_match_sklearn(dataframe):
    X = np.arange(36).reshape(12, 3)
    X = pd.DataFrame(X, index=np.arange(100, 112)) if dataframe else csr_matrix(X)
    y = np.arange(12) ** 2
    pipeline = make_pipeline(StandardScaler(with_mean=False), Ridge(solver="lsqr"))
    scoring = "neg_mean_squared_error"
    cv = KFold(3, shuffle=True, random_state=2)
    search = HypONIC(pipeline, X, y, cv=cv, scoring=scoring, max_evals=4, seed=4)
    _, score = search.optimize({"ridge__alpha": (0.01, 20.0)})
    assert score == max(search.cv_results_["mean_test_score"]) < 0
    for i, params in enumerate(search.cv_results_["params"]):
        expected = cross_val_score(
            pipeline.set_params(**params), X, y, cv=cv, scoring=scoring
        )
        observed = [search.cv_results_[f"split{k}_test_score"][i] for k in range(3)]
        np.testing.assert_allclose(observed, expected)
        assert search.cv_results_["mean_test_score"][i] == pytest.approx(
            expected.mean()
        )
    assert isinstance(search.X, type(X))


@pytest.mark.parametrize("classes", [2, 3])
def test_probability_loss_matches_negative_scorer(classes):
    X = np.arange(36)[:, None]
    y = (X[:, 0] % classes).astype(str)
    model = DecisionTreeClassifier(random_state=7, max_depth=3)
    expected = cross_val_score(model, X, y, cv=3, scoring="neg_log_loss").mean()
    search = HypONIC(model, X, y, cv=3, max_evals=1)
    assert search.optimize({"max_depth": [3]})[1] == pytest.approx(-expected)
    assert search.n_fits_ == 3


@pytest.mark.parametrize("cv", [[], [([0, 1], [1, 2])], [([-1], [2])]])
def test_invalid_splits_rejected_before_fit(cv):
    search = HypONIC(Ridge(), np.arange(3)[:, None], np.arange(3), cv=cv)
    with pytest.raises(ValueError):
        search.optimize({"alpha": [1]})
    assert search.n_fits_ == 0


def test_noncloneable_model_is_rejected_before_training():
    class RememberRows:
        def set_params(self, **params):
            return self

        def fit(self, X, y):
            pytest.fail("A deepcopy of the original model cannot be used for CV")

    X = np.arange(12)[:, None]
    search = HypONIC(RememberRows(), X, np.ones(12), "mse", cv=3, max_evals=1)
    with pytest.raises(TypeError, match="clone"):
        search.optimize({"dummy": [0]})
    assert search.n_fits_ == 0


def test_repeated_search_reuses_materialized_indices():
    X = np.arange(12)[:, None]
    search = HypONIC(Ridge(), X, X.ravel(), cv=KFold(3).split(X), max_evals=1)
    first = search.optimize({"alpha": [1.0]})
    search.splits_[0][0][:] = 0
    assert search.optimize({"alpha": [1.0]}) == first
    assert search.n_fits_ == 3


def test_splitter_called_once_per_search():
    class CountingFolds(KFold):
        calls = 0

        def split(self, X, y=None, groups=None):
            self.calls += 1
            return super().split(X, y, groups)

    cv = CountingFolds(2)
    X = np.arange(10)[:, None]
    search = HypONIC(Ridge(), X, X.ravel(), cv=cv, max_evals=3)
    for count in (1, 2):
        search.optimize({"alpha": [1.0]})
        assert cv.calls == count
        assert search.n_fits_ == 6


@pytest.mark.parametrize("refit", [False, True])
def test_result_mutation_cannot_change_winner(refit):
    X = np.arange(12.0)[:, None]
    search = HypONIC(Ridge(), X, X.ravel(), cv=3, refit=refit, max_evals=1)
    params, _ = search.optimize({"alpha": [1.0]})
    params["alpha"] = 100.0
    search.get_optimized_parameters()["alpha"] = 200.0
    winner = search.cv_results_["params"][search.best_index_]
    assert search.get_optimized_model().alpha == winner["alpha"] == 1.0
    assert search.get_optimized_parameters() == winner


@pytest.mark.parametrize("algorithm", [hp.GA, hp.PSO, hp.IWPSO, hp.Random, hp.SA])
def test_failed_validation_clears_previous_optimizer_results(algorithm):
    X = np.arange(12.0)[:, None]
    search = HypONIC(
        Ridge(), X, X.ravel(), cv=3, optimizer=algorithm, population_size=2, epoch=1
    )
    search.optimize({"alpha": [1]})
    history = search.optimizer.history
    score = search.get_optimized_metric()
    with pytest.raises(ValueError, match="alpah"):
        search.optimize({"alpah": [1]})
    assert search.n_fits_ == 0
    if algorithm is not hp.SA:
        assert search.optimizer.n_evals == 0
    assert history.get_global_best()[1] == score
    assert search.optimizer.history is None
    assert search.optimizer.get_best_score() is None
