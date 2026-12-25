import numpy as np
import pytest

import hyponic as hp
from benchmarks.routerbench.policy import CUTS, SPACE, Router, Validation, decode, grid
from benchmarks.routerbench.protocol import Outcomes

pytestmark = pytest.mark.integration


@pytest.fixture
def routing():
    train = ["short word", "long word here"] * 8
    scores = Outcomes(np.array([[1, 0], [0, 1]] * 8), np.array([[1, 5]] * 16))
    prompts = ["short word", "long word here", "unseen"]
    labels = Outcomes(np.array([[1, 0], [0, 1], [1, 1]]), np.array([[1, 5]] * 3))
    return Validation.prepare(Router(train, scores), prompts, labels)


def test_decisions_are_blind_to_outcomes(routing):
    v = routing
    assert len(set(grid())) == 688
    assert "unseen" not in v.router.words[0].vocabulary_
    for cut in (0, len(CUTS) // 2, len(CUTS) - 1):
        policy = decode(dict(cut=cut, vocab=0, alpha=0))
        choices = v.router.decide(v.prompts, policy)
        before = v.score(policy)
        assert before == v.outcomes.score(choices)
        if cut != len(CUTS) // 2:
            assert np.all(choices == (cut == 0))
        changed = Outcomes(1 - v.outcomes.correct, 2 * v.outcomes.costs)
        another = Validation.prepare(v.router, v.prompts, changed)
        assert another.score(policy) != before
        np.testing.assert_array_equal(choices, another.router.decide(v.prompts, policy))


def test_study_reopens_without_charging_simulated_prices(routing, tmp_path):
    versions = {"model": "ridge", "data": "fixture-1", "evaluator": "floor-1"}
    options = dict(method="random", seed=11, max_evals=20)
    expected = hp.Study(SPACE, **options)
    result = expected.run(routing)
    with hp.Journal(tmp_path / "router", versions=versions) as log:
        first = hp.Study(SPACE, journal=log, **options)
        for _ in range(7):
            trial = first.ask()[0]
            first.tell(trial.id, routing(trial.params))
    with hp.Journal(tmp_path / "router", versions=versions) as log:
        resumed = hp.Study(SPACE, journal=log, **options)
        assert resumed.run(routing) == result
        assert [(t.params, t.value) for t in resumed.trials] == [
            (t.params, t.value) for t in expected.trials
        ]
        assert log.budget.confirmed == 0


def test_synthetic_router_example(capsys):
    from examples.routerbench import main

    main()
    output = capsys.readouterr().out
    assert "Synthetic data, arbitrary cost units" in output
    assert "Always strong  12 correct, cost 60" in output
    assert "IWPSO router   12 correct, cost 36" in output
