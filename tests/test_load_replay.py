import numpy as np
import pytest

from benchmarks.load.forecast import (
    DAYS,
    GRID,
    PANELS,
    START,
    coefficients,
    errors,
    examples,
    groups,
    stats,
)
from benchmarks.load.replay import POLICIES, choose, validation

pytestmark = pytest.mark.integration


def test_disjoint_portfolios_and_group_folds():
    assert sorted(np.concatenate(PANELS)) == list(range(370))
    assert {len(p) for p in PANELS} == {21, 22}
    for panel in range(17):
        for t in [-2, 0, 1, 2, 3]:
            g = groups(panel, t)
            assert len(set(map(frozenset, g.reshape(-1, 5)))) == 15
            assert np.all(np.sort(g.reshape(5, 15), axis=1) == np.arange(15))


def test_calendar_and_causal_normalization():
    load = np.arange((START + 2 * DAYS) * 24, dtype=float).reshape(1, -1, 24)
    x, _, scale, base, y = examples(load, 0)
    assert y[0, 0] == START * 24
    assert y[0, -1] == (START + DAYS) * 24 - 1
    assert scale[0, 0] == load[0, START - 28 : START].mean()
    assert base[0, 1] == np.mean(load[0, START - np.arange(7, 29, 7), 1])
    assert x[0, 0, -1] * scale[0, 0] == pytest.approx((START - 2) * 24)
    load[:, START:] = 0
    new = examples(load, 0)
    for before, after in zip((x, scale, base), (new[0], new[2], new[3])):
        np.testing.assert_array_equal(before[:, :24], after[:, :24])
    assert np.all(new[2][:, -24:] == 1)


def test_oof_against_direct_ridge_and_future_perturbation():
    load = np.random.default_rng(42).uniform(0, 20, (15, START + 1, 24))
    oof = validation(load, 0, 0)
    ids = groups(0, 0)[0, 0]
    train = np.setdiff1d(np.arange(15), ids)
    data = examples(load, -2)
    valid = examples(load, -1)
    x = data[0][train].reshape(-1, 7)
    y = data[1][train].ravel()
    for i in [0, 2, 10, 14]:
        k, penalty = GRID[i]
        pred = valid[3][ids].copy()
        if k:
            design = np.vstack([x[:, :k], np.sqrt(len(x) * penalty) * np.eye(k)])
            b = np.linalg.lstsq(design, np.r_[y, np.zeros(k)], rcond=None)[0]
            pred += valid[2][ids] * (valid[0][ids, :, :k] @ b)
        np.testing.assert_allclose(
            oof[0, ids, i],
            np.abs(valid[4][ids] - np.maximum(0, pred)).mean(axis=1),
            rtol=1e-10,
        )
    load[:, START:] += 1e5
    np.testing.assert_array_equal(validation(load, 0, 0), oof)
    beta = coefficients(stats(data), train, [2])
    np.testing.assert_allclose(errors(valid, ids, beta)[:, 0], oof[0, ids, 2])


def test_rule_uses_own_previous_setting():
    oof = np.full((5, 15, len(GRID)), 100.0)
    previous = dict.fromkeys(POLICIES, 3)
    oof[:, :9, 1] = 90
    choices = choose(oof, 0, 0, previous)
    assert choices == dict(Keep=3, Grouped=1, Repeated=1, Margin=1, Conservative=3)
    oof[:, :10, 1] = 90
    assert choose(oof, 0, 1, choices)["Conservative"] == 1
    oof[3:, :, 1] = 100
    assert choose(oof, 0, 2, choices)["Conservative"] == 3
    with pytest.raises(ValueError):
        choose(oof[:, :14], 0, 0, choices)
