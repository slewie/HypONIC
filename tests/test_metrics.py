import numpy as np
import pytest
from sklearn import metrics
from sklearn.linear_model import Ridge
from sklearn.svm import SVC

import hyponic as hp


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_log_loss_matches_sklearn_with_reordered_string_classes(dtype):
    y = np.array(["cat", "dog", "bird"])
    p = np.array([[0, 1, 0], [0.1, 0.1, 0.8], [1, 0, 0]], dtype=dtype)
    expected = metrics.log_loss(y, p)
    assert hp.log_loss(y, p) == pytest.approx(expected, abs=1e-7)
    assert hp.log_loss(y, p[:, ::-1], labels=["dog", "cat", "bird"]) == pytest.approx(
        expected, abs=1e-7
    )
    assert hp.categorical_crossentropy(np.eye(3)[[1, 2, 0]], p) == pytest.approx(
        expected, abs=1e-7
    )
    assert expected < hp.log_loss(y, np.ones_like(p) / 3)


@pytest.mark.unit
def test_multiclass_loss_uses_true_class_probabilities():
    probabilities = np.full((3, 3), 0.1)
    np.fill_diagonal(probabilities, 0.8)
    assert hp.log_loss(np.arange(3), probabilities) == pytest.approx(-np.log(0.8))


@pytest.mark.unit
def test_binary_endpoints_and_string_labels():
    labels = np.array([0, 1])
    with np.errstate(divide="raise", invalid="raise"):
        assert hp.binary_crossentropy(labels, labels.astype(float)) == pytest.approx(0)

    y = ["no", "yes", "yes"]
    predictions = ([0, 1, 1], [1, 0, 0], [0.1, 0.5, 0.6])
    losses = [hp.binary_crossentropy(y, p) for p in predictions]
    for loss, p in zip(losses, predictions):
        assert loss == pytest.approx(metrics.log_loss(y, np.asarray(p, dtype=float)))
    perfect, inverted, uncertain = losses
    assert perfect < uncertain < inverted
    assert hp.accuracy(y, y) == 1


@pytest.mark.unit
@pytest.mark.parametrize("p", [[-1, 2], [np.nan, 0], [0.1], [[0.3, 0.2]] * 2])
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):
        hp.log_loss([0, 1], p)


@pytest.mark.integration
def test_regression_inference_and_explicit_override():
    X = np.arange(6)[:, None]
    y = np.array([0, 1, 0, 1, 0, 1])
    assert hp.HypONIC(Ridge(), X, y).metric is hp.mse
    assert hp.HypONIC(object(), X, y, problem_type="regression").metric is hp.mse
    assert hp.HypONIC(object(), X, y.astype(str)).metric is hp.binary_crossentropy
    assert hp.HypONIC(object(), X, y, "mean_squared_error").metric is hp.mse
    with pytest.raises(ValueError, match="problem_type"):
        hp.HypONIC(object(), X, y, problem_type="unknown")


@pytest.mark.integration
def test_scorer_sign_and_metric_dispatch():
    X = np.arange(6)[:, None]
    y = np.array([0, 1, 0, 1, 0, 1])
    model = Ridge().fit(X, y)
    search = hp.HypONIC(model, X, y, scoring="neg_mean_squared_error")
    assert search.minmax == "max"
    assert search._score(model, X, y) == pytest.approx(-hp.mse(y, model.predict(X)))
    with pytest.raises(ValueError, match="either"):
        hp.HypONIC(model, X, y, "mse", scoring="r2")
    with pytest.raises(ValueError, match="predict_proba"):
        hp.HypONIC(SVC(), X, y, "log_loss")._score(SVC().fit(X, y), X, y)


@pytest.mark.unit
def test_rmsle_domain_and_reference():
    # Both absolute log1p differences are log(2).
    actual = np.array([0.0, 3.0])
    assert hp.rmsle(actual, np.ones_like(actual)) == pytest.approx(np.log(2.0))
    y, p = [0, 3, 100], [2, 1, 101]
    assert hp.rmsle(y, p) == pytest.approx(metrics.root_mean_squared_log_error(y, p))
    for bad in (-1, -3, np.nan, np.inf):
        with pytest.raises(ValueError, match="RMSLE"):
            hp.rmsle([bad], [1])


@pytest.mark.unit
@pytest.mark.parametrize("y", [[1, 2, 4], [3, 3, 3]])
def test_regression_scores_match_sklearn_on_integer_targets(y):
    predictions = [1, 3, 5]
    for metric, reference in [
        (hp.mae, metrics.mean_absolute_error),
        (hp.mse, metrics.mean_squared_error),
        (hp.rmse, metrics.root_mean_squared_error),
        (hp.r2, metrics.r2_score),
    ]:
        assert metric(y, predictions) == pytest.approx(reference(y, predictions))


@pytest.mark.unit
@pytest.mark.parametrize("negative,positive", [(0, 1), (-1, 1), (2, 1), ("cat", "dog")])
def test_binary_metrics_follow_positive_label(negative, positive):
    y = [negative, negative, positive, positive, positive]
    pred = [positive, positive, positive, negative, positive]
    for metric, reference in [
        (hp.precision, metrics.precision_score),
        (hp.recall, metrics.recall_score),
        (hp.f1_score, metrics.f1_score),
    ]:
        expected = reference(y, pred, pos_label=positive)
        assert metric(y, pred, pos_label=positive) == pytest.approx(expected)
    for beta in (0, 0.5, 1, 2, np.inf):
        expected = metrics.fbeta_score(y, pred, beta=beta, pos_label=positive)
        assert hp.fbeta(y, pred, beta, pos_label=positive) == pytest.approx(expected)
    np.testing.assert_array_equal(
        hp.confusion_matrix(y, pred, pos_label=positive), [[2, 2], [1, 0]]
    )


@pytest.mark.unit
def test_binary_label_validation():
    with pytest.raises(ValueError, match="pos_label"):
        hp.f1_score(["cat", "dog"], ["cat", "dog"])
    with pytest.raises(ValueError, match="two classes"):
        hp.precision([1, 2, 3], [1, 1, 1])
    with pytest.raises(ValueError, match="beta"):
        hp.fbeta([1], [1], beta=-1)
    assert hp.recall([0, 0], [0, 0]) == 0
    assert hp.f1_score([1, 1], [0, 0]) == 0


@pytest.mark.integration
def test_binary_string_scorer_on_validation_folds():
    from sklearn.dummy import DummyClassifier

    X = np.arange(12.0)[:, None]
    labels = np.tile(["cat", "dog"], 6)
    search = hp.HypONIC(
        DummyClassifier(strategy="constant"),
        X,
        labels,
        scoring=metrics.make_scorer(hp.f1_score, pos_label="dog"),
        cv=3,
        optimizer=hp.Random,
        seed=7,
        max_evals=5,
    )
    params, value = search.optimize({"constant": ["dog", "cat"]})
    assert params == {"constant": "dog"}
    assert value == pytest.approx(2 / 3)
    assert search.n_fits_ == 6
