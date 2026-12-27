import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from benchmarks.legacy import compare, repeat

pytestmark = pytest.mark.integration
DATA = Path(compare.__file__).parent


def records():
    return [json.loads(line) for line in (DATA / "runs.jsonl").read_text().splitlines()]


def test_stored_comparison_replays(tmp_path):
    rows = records()
    assert len(rows) == 576 and sum(r["calls"] for r in rows) == 69696
    compare.report(rows[::-1], tmp_path)
    for name in ("results.md", "pairs.svg"):
        assert (DATA / name).read_text(encoding="utf-8") == (tmp_path / name).read_text(
            encoding="utf-8"
        )
    ElementTree.parse(tmp_path / "pairs.svg")


def test_replay_checks_pairing_counts_and_scores():
    rows = records()
    for change in (
        dict(point=[6] * 5),
        dict(calls=120),
        dict(score=0),
        dict(initial=0),
        dict(unique=122),
    ):
        with pytest.raises(ValueError):
            compare.validate([{**rows[0], **change}, *rows[1:]])
    with pytest.raises(ValueError, match="Duplicate"):
        compare.validate([rows[0], *rows])
    with pytest.raises(ValueError, match="Missing"):
        compare.validate(rows[:-1])


def test_controls_have_the_stated_optimum_and_reproduce():
    for case in compare.CASES:
        assert compare.objective(case, compare.TARGET) == 0
    assert compare.objective("Quadratic", compare.TARGET + 1) == 11111
    assert compare.objective("Rosenbrock", compare.TARGET + 1) == 1604
    assert compare.objective("Rastrigin", compare.TARGET + 0.5) == pytest.approx(101.25)
    assert compare.objective("Negative L1", compare.TARGET + 1) == -5
    for method in compare.METHODS:
        a = compare.run(method, "Negative L1", 100)
        assert a == compare.run(method, "Negative L1", 100)


def test_runtime_audit_rejects_wrong_start_and_returned_pair(monkeypatch):
    cls = compare.METHODS[0]
    solve = cls.solve

    def corrupt(self, problem):
        x, v = solve(self, problem)
        return x, v + 1

    monkeypatch.setattr(cls, "solve", corrupt)
    with pytest.raises(ValueError, match="Returned pair"):
        compare.run(cls, "Quadratic", 100)
    monkeypatch.setattr(compare, "start", lambda seed, design: np.zeros((12, 5)))
    with pytest.raises(ValueError, match="initial population"):
        compare.run(cls, "Quadratic", 100)


def test_replay_recomputes_ties_without_mutating_the_archive(tmp_path):
    rows = records()
    baseline = {
        (r["case"], r["seed"]): r["point"] for r in rows if r["method"] == "Random"
    }
    ties = [
        r
        for r in rows
        if r["method"] != "Random" and r["point"] == baseline[r["case"], r["seed"]]
    ]
    assert len(ties) == 6
    for r in ties:
        r["score"] = float(np.nextafter(r["score"], 0))
    before = json.dumps(rows)
    compare.report(rows, tmp_path)
    assert json.dumps(rows) == before
    for name in ("results.md", "pairs.svg"):
        assert (DATA / name).read_text(encoding="utf-8") == (tmp_path / name).read_text(
            encoding="utf-8"
        )


def test_replay_rejects_impossible_random_records_and_invalid_types():
    rows = records()
    assert rows[0]["method"] == "Random"
    for change in (
        dict(point=compare.TARGET.tolist(), score=0.0),
        dict(unique=120),
        dict(seed=100.0),
        dict(unique=120.4),
        dict(calls=121.0),
        dict(point=[False] * 5),
        dict(score=True),
        dict(initial=float("inf")),
    ):
        with pytest.raises(ValueError):
            compare.validate([{**rows[0], **change}, *rows[1:]])


def test_runtime_audit_checks_even_losing_random_draws(monkeypatch):
    cls = compare.METHODS[0]
    propose = cls._propose

    def truncate(self):
        points = propose(self)
        points[-1] = points[0]
        return points

    monkeypatch.setattr(cls, "_propose", truncate)
    with pytest.raises(ValueError, match="Random trajectory"):
        compare.run(cls, "Quadratic", 100)


def test_sign_test_and_holm_family():
    assert repeat.sign_test(0, 0) == 1
    assert repeat.sign_test(21, 21) == 1
    assert repeat.sign_test(48, 0) == 2**-47
    # In eight fair trials, zero or one win has probability (1 + 8) / 256.
    assert repeat.sign_test(1, 7) == repeat.sign_test(7, 1) == 18 / 256
    # Includes tied p-values, a decreasing uncorrected product and a cap at one.
    assert repeat.holm([0.04, 0.04, 0.01, 0.8, 0.9]) == pytest.approx(
        [0.16, 0.16, 0.05, 1.0, 1.0]
    )


@pytest.mark.slow
def test_repeat_runs_and_report_replay(tmp_path):
    source = DATA / "repeat" / "runs.jsonl"
    groups = repeat.read_series(source)
    assert sum(map(len, groups.values())) == 4032
    assert sum(r["calls"] for group in groups.values() for r in group) == 493632
    assert repeat.PRIMARY.seeds == range(20000, 20048)
    assert repeat.PRIMARY.split and repeat.PRIMARY.budget == 121
    repeat.analyze(source, tmp_path)
    for name in ("analysis.md", "results.md", "pairs.svg"):
        assert (DATA / "repeat" / name).read_text(encoding="utf-8") == (
            tmp_path / name
        ).read_text(encoding="utf-8")
    ElementTree.parse(tmp_path / "pairs.svg")


def test_split_starts_and_independent_random_tail():
    design = repeat.PRIMARY
    seed = design.seeds.start
    points = compare.random_points(seed, design)
    expected = np.random.default_rng([seed, 0, 793]).uniform(-5, 5, (109, 5))
    np.testing.assert_array_equal(points[:12], compare.start(seed))
    np.testing.assert_array_equal(points[12:], expected)
    assert not np.array_equal(points[12:], compare.random_points(seed)[12:])
    # Observe the actual first post-start draw of every solver.
    for index, cls in enumerate(compare.METHODS):
        from unittest.mock import patch

        original = cls.evolve
        seen = []

        def check_state(self, epoch):
            if not seen:
                seen.append(self.rng.bit_generator.state)
            return original(self, epoch)

        with patch.object(cls, "evolve", check_state):
            compare.run(cls, "Quadratic", seed, design)
        assert seen == [np.random.default_rng([seed, index, 793]).bit_generator.state]


def test_replay_rejects_relabelled_tails_and_unexpected_series(tmp_path):
    groups = repeat.read_series(DATA / "repeat" / "runs.jsonl")
    with pytest.raises(ValueError, match="Random record"):
        compare.validate(groups["matched"], repeat.DESIGNS["split"])
    with pytest.raises(ValueError, match="counts"):
        compare.validate(groups["short"], repeat.DESIGNS["long"])
    with pytest.raises(ValueError, match="unknown run"):
        compare.validate(groups["fresh"], compare.ORIGINAL)
    bad = tmp_path / "wrong.jsonl"
    bad.write_text('{"series":"unknown"}')
    with pytest.raises(ValueError, match="Unknown series"):
        repeat.read_series(bad)
