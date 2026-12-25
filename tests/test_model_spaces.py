"""Check automatic parameter bounds and pairwise CV against sklearn."""

from importlib import import_module

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.linear_model import LinearRegression
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

import hyponic as hp
from hyponic.config.sklearn_models import default_space, models_dict

pytestmark = pytest.mark.integration

X = np.arange(12.0)[:, None]
Y = np.tile([1, 2], 6)


@pytest.mark.parametrize("model", [KNeighborsClassifier(), KNeighborsRegressor()])
def test_automatic_neighbors_use_smallest_fold(model):
    splits = [(np.arange(5), np.arange(5, 12)), (np.arange(5, 12), np.arange(5))]
    search = hp.HypONIC(model, X, Y, cv=iter(splits), seed=0, max_evals=2)
    search.optimize()
    assert search.space_.dimensions["n_neighbors"].values == tuple(range(1, 6))
    assert search.n_fits_ == 4


def test_explicit_neighbors_are_not_silently_overridden():
    search = hp.HypONIC(KNeighborsClassifier(), X, Y, cv=3, seed=0, max_evals=1)
    with pytest.raises(ValueError, match="n_neighbors"):
        search.optimize({"n_neighbors": [9]})
    assert search.space_.dimensions["n_neighbors"].values == (9,)


@pytest.mark.parametrize("frame", [False, True])
def test_precomputed_kernel_uses_training_columns_in_fold_order(frame):
    gram = rbf_kernel(X, gamma=0.1)
    cv = KFold(3, shuffle=True, random_state=4)
    reference = cross_val_score(
        SVC(kernel="precomputed"), gram, Y, cv=cv, scoring="accuracy"
    )
    data = pd.DataFrame(gram, index=np.arange(100, 112)) if frame else gram
    search = hp.HypONIC(
        SVC(), data, Y, cv=cv, scoring="accuracy", max_evals=1, refit=True
    )
    _, score = search.optimize({"kernel": ["precomputed"]})
    observed = [search.cv_results_[f"split{i}_test_score"][0] for i in range(3)]
    np.testing.assert_allclose(observed, reference)
    assert score == pytest.approx(reference.mean())
    assert search.get_optimized_model().shape_fit_ == gram.shape


def test_pairwise_sparse_slicing_preserves_both_axes():
    gram = rbf_kernel(X)
    search = hp.HypONIC(KNeighborsClassifier(metric="precomputed"), csr_matrix(gram), Y)
    rows, cols = np.array([3, 5]), np.array([2, 1, 7])
    np.testing.assert_allclose(
        search._rows(rows, cols).toarray(), gram[np.ix_(rows, cols)]
    )


def test_invalid_precomputed_shape_is_rejected_before_training():
    search = hp.HypONIC(SVC(kernel="precomputed"), X, Y, cv=3, metric="accuracy")
    with pytest.raises(ValueError, match="square"):
        search.optimize({"C": [1.0]})
    assert search.n_fits_ == 0


def test_refit_does_not_center_original_features_in_place():
    data = X.copy()
    search = hp.HypONIC(
        LinearRegression(copy_X=False), data, Y, cv=3, refit=True, max_evals=1
    )
    search.optimize({"fit_intercept": [True]})
    np.testing.assert_array_equal(data, X)


@pytest.mark.parametrize("model_key", models_dict)
def test_builtin_space_parameter_names_exist(model_key):
    path, name = model_key.split("'")[1].rsplit(".", 1)
    model = getattr(import_module(path), name)()
    params = default_space(model, min_train_size=8)
    assert params and params.keys() <= model.get_params().keys()


def test_default_tree_criteria_can_be_fitted():
    model = DecisionTreeRegressor(random_state=7)
    for criterion in default_space(model)["criterion"]:
        model.set_params(criterion=criterion).fit(X, Y)
