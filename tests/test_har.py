import numpy as np
import pytest

from benchmarks.har.model import DEV, GROUPS, TRANSFER, Fold, Sample
from benchmarks.har.search import METHODS, run, population, schedule
from benchmarks.compare import single_worker
from benchmarks.har.pilot import freeze, load, pilot

pytestmark = pytest.mark.integration


def toy():
    rng = np.random.default_rng(42)
    return Sample(
        rng.normal(size=(240, 110)),
        np.eye(6)[np.arange(240) % 6],
        np.repeat([1, 2, 3, 4], 60),
    )


def test_subject_groups_and_training_only_transforms():
    assert len(set(DEV + TRANSFER)) == 21
    assert tuple(map(len, GROUPS)) == (5, 5, 5)
    sample = toy()
    train, valid = sample.subset([1, 2]), sample.subset([3, 4])
    with pytest.raises(ValueError, match="overlap"):
        Fold.fit(train, train)
    a = Fold.fit(train, valid)
    valid.x *= 5
    b = Fold.fit(train, valid)
    np.testing.assert_array_equal(a.train, b.train)
    np.testing.assert_array_equal(a.cross, b.cross)
    assert a.verify()[0] < 1e-9
    for d in (1, 10, 50):
        assert a.evaluate(np.zeros(d)) == a.evaluate(np.zeros(1))


def test_equal_subject_weight_and_per_class_recall():
    sample = toy()
    valid = sample.subset([3, 4])
    fold = Fold.fit(sample.subset([1, 2]), valid)
    fold.actual = np.eye(6)[np.arange(len(valid.y)) % 6]
    fold.valid[:] = 0
    fold.mean = np.eye(6)[0]
    people = np.array([3] * 7 + [4] * 113)
    report = fold.transfer(np.zeros(10), people)
    assert report["accuracy"] == pytest.approx(1 / 6)
    # Class zero occurs twice in the first seven rows and 18 more times.
    assert report["loss"] == pytest.approx((2 * 5 / 7 + 2 * 95 / 113) / 2)


def test_paired_starts_and_order():
    for pair in range(6):
        x = population(pair, 50)
        assert not x[0].any()
        np.testing.assert_array_equal(x[:, ::5], population(pair, 10))
        assert len(set(schedule(pair))) == 12
    assert len({next(schedule(p))[0] for p in range(6)}) == 6


class Bowl:
    def evaluate(self, x, gradient=False):
        residual = x - 0.31
        score = float(residual @ residual)
        return (score, 2 * residual) if gradient else score


@pytest.mark.parametrize("method", (*METHODS, "LBFGSB", "Sensitivity", "Grid"))
def test_real_adapters_on_bowl(method):
    log = []
    d = {"Grid": 1, "Sensitivity": 50}.get(method, 10)
    with single_worker():
        result = run(method, d, 0, [Bowl()] * 3, log)
    if method in METHODS:
        assert len(log) == 120
        assert len(set(tuple(row["x"]) for row in log)) > 10
    elif method == "LBFGSB":
        assert result["cv"] < 1e-12
    else:
        assert len(log) == (204 if method == "Sensitivity" else 9)
    assert result["index"] == np.argmin([r["folds"][0] for r in log])
    assert all(len(r["folds"]) == 3 for r in log)


def test_frozen_selection_rejects_mutation(tmp_path):
    log = [{"x": [0.0]}] * 9
    runs = [
        dict(method=m, d=1, pair=-1, index=0, first=0) for m in ("Sensitivity", "Grid")
    ]
    checksum = freeze(tmp_path, log, runs, {})
    assert load(tmp_path, checksum)[0]["selected"]["Center"] == 4
    (tmp_path / "traces.json.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="trace"):
        load(tmp_path, checksum)
    (tmp_path / "selection.json").write_text("{}")
    with pytest.raises(ValueError, match="selection"):
        load(tmp_path, checksum)


def test_pilot_rejects_unverified_data_and_preserves_partial_log(tmp_path):
    path = tmp_path / "data"
    archive = tmp_path / "invalid.zip"
    archive.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="UCI"):
        pilot(archive, path)
    assert (path / "partial.json.gz").exists()
    assert not (path / "transfer.json").exists()
    with pytest.raises(FileExistsError):
        pilot(archive, path)
