import pytest

from examples.source_replay import replay, sample_log


def test_known_optimum():
    train = [tuple(int(i == j) for i in range(7)) for j in (1, 3, 5)]
    result = replay(train, [(0,) * 7], "exhaustive")
    assert result.subset == (1, 3, 5)
    assert (result.train_hits, result.test_hits) == (3, 0)


@pytest.mark.parametrize("method,budget", [("greedy", 18), ("random", 18), ("exhaustive", 35)])
def test_budget_and_holdout(method, budget):
    train, test = sample_log()
    result = replay(train, test, method)
    assert result.unique == result.proposals == budget
    assert len(set(result.subset)) == 3
    assert result.train_hits <= replay(train, test, "exhaustive").train_hits
    for bit in (0, 1):
        changed = replay(train, [(bit,) * 7] * len(test), method)
        assert changed.subset == result.subset
        assert changed.train_hits == result.train_hits
        assert changed.test_hits == bit * len(test)


@pytest.mark.parametrize("bad", [[], [(0,) * 6], [(None,) + (0,) * 6], [(2,) * 7]])
def test_missing_is_not_a_miss(bad):
    with pytest.raises(ValueError, match="complete"):
        replay(bad, [(0,) * 7], "greedy")
