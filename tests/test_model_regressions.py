"""Small reproductions of the model-selection issues in 0.1.1."""

import numpy as np
import pytest

from hyponic import Discrete, HypONIC, binary_crossentropy, log_loss, rmsle


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="M2-01 binary cross-entropy returns NaN for perfect predictions",
)
def test_binary_loss_at_probability_endpoints():
    labels = np.array([0, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        loss = binary_crossentropy(labels, labels.astype(float))
    assert loss == pytest.approx(0.0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="M2-01 log loss does not select the probability of the true class",
)
def test_multiclass_loss_uses_true_class_probabilities():
    probabilities = np.full((3, 3), 0.1)
    np.fill_diagonal(probabilities, 0.8)
    assert log_loss(np.arange(3), probabilities) == pytest.approx(-np.log(0.8))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="M2-01 RMSLE takes the log after computing RMSE",
)
def test_rmsle_compares_log_transformed_values():
    y = np.array([0.0, 3.0])
    prediction = np.array([1.0, 1.0])
    assert rmsle(y, prediction) == pytest.approx(np.log(2.0))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="M2-03 mixed categories are coerced to strings",
)
def test_mixed_categories_keep_their_types():
    dimension = Discrete([1, "auto"])
    assert dimension.get_value(0) == 1
    assert dimension.get_value(1) == "auto"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="M2-02 model selection evaluates on the training rows",
)
def test_model_selection_scores_unseen_rows():
    class Memorizer:
        def set_params(self, **params):
            return self

        def fit(self, X, y):
            self.seen = set(X[:, 0])
            return self

        def predict(self, X):
            return np.array([float(i in self.seen) for i in X[:, 0]])

    # All labels are zero. Only a row seen during fit gets a prediction of one.
    X = np.arange(10).reshape(-1, 1)
    search = HypONIC(Memorizer(), X, np.zeros(10), "mse", epoch=1, population_size=2)
    _, score = search.optimize({"dummy": [0]})
    assert score == 0.0
