from copy import deepcopy

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from benchmarks.applied import objectives as obj
from benchmarks.applied.protocol import TASKS

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("task", TASKS)
def test_independent_fold_calculation_and_ids(task):
    data, check, full, manifest = obj.prepare(task)
    ids = manifest["pilot"]["rows"]
    assert set(ids).isdisjoint(manifest["check"] + manifest["reserved"])
    assert sorted(ids + manifest["check"]) == sorted(manifest["development"]["rows"])
    assert len(full.y) == len(ids) + len(check[1])
    params = task.controls()["manual"]
    actual = obj.evaluate(task, data, params)
    errors = []
    for i, (train, valid) in enumerate(data.folds):
        assert np.array_equal(np.array(ids)[valid], manifest["pilot"]["validation"][i])
        scaler = StandardScaler().fit(data.x[train])
        model = (SVC if task.name == "digits" else SVR)(**params)
        model.fit(scaler.transform(data.x[train]), data.y[train])
        diff = model.predict(scaler.transform(data.x[valid])) - data.y[valid]
        errors.extend(diff)
        assert actual["folds"][i]["n"] == len(diff)
    want = (
        np.mean(np.array(errors) != 0)
        if task.name == "digits"
        else np.sqrt(np.mean(np.square(errors)))
    )
    assert actual["score"] == pytest.approx(want)
    assert obj.refit(task, data, params, check)["n"] == len(check[1])
    bad = deepcopy(manifest)
    bad["pilot"]["validation"][0][0] = bad["reserved"][0]
    with pytest.raises(ValueError, match="split"):
        obj.prepare(task, expected=bad)


def test_raw_data_reserved_labels_and_pilot_labels_do_not_enter_search(monkeypatch):
    x, y = obj.load_diabetes(return_X_y=True, scaled=False)

    def load(*, return_X_y, scaled):
        assert return_X_y and not scaled
        return x, y

    monkeypatch.setattr(obj, "load_diabetes", load)
    task = TASKS[1]
    data, _, _, manifest = obj.prepare(task)
    y[manifest["reserved"] + manifest["check"]] += 1000
    other = obj.prepare(task)[0]
    assert np.array_equal(data.y, other.y)
    assert np.array_equal(data.x, x[manifest["pilot"]["rows"]])
    assert (
        obj.evaluate(task, data, {})["score"] == obj.evaluate(task, other, {})["score"]
    )


def test_overlap_invalid_predictions_and_failed_fit(monkeypatch):
    with pytest.raises(ValueError):
        obj._partition([0, 1], [1, 2], 4)
    task = TASKS[1]
    data = obj.prepare(task)[0]
    result = obj.evaluate(task, data, {"C": -1})
    assert result["score"] is None and len(result["folds"]) == 1
    assert result["folds"][0]["error"]
    monkeypatch.setattr(SVR, "predict", lambda self, x: np.full(len(x), np.nan))
    assert obj.evaluate(task, data, {})["score"] is None
    with pytest.raises(TimeoutError):
        obj.evaluate(task, data, {}, deadline=0)
