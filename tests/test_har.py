import numpy as np
import pytest

from benchmarks.har.model import DEV, GROUPS, TRANSFER, Fold, Sample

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
