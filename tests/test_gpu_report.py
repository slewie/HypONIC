from pathlib import Path
from xml.etree import ElementTree

import pytest

from benchmarks.gpu import profile_report, repeat
from benchmarks.gpu.figures import population, tuning
from benchmarks.gpu.transfer import break_even, payback, render

pytestmark = pytest.mark.integration
DATA = Path(__file__).parents[1] / "benchmarks" / "gpu" / "data"


def test_payback_charges_setup_and_handles_no_saving():
    assert break_even(1, 10, 7) == 334
    assert break_even(-1, 10, 7) == 0
    assert break_even(1, 10, 10) is None
    assert break_even(1, 10, 11) is None
    with pytest.raises(ValueError):
        break_even(1, float("nan"), 10)
    assert payback([None, 3, None]) == "3 (1/3)"


def test_rebuild_holdout_and_figures():
    assert render(DATA) == (DATA / "transfer.md").read_text(encoding="utf-8")
    second = DATA / "repeat"
    assert repeat.render(DATA) == (second / "timings.md").read_text(encoding="utf-8")
    assert profile_report.render(second) == (second / "population.md").read_text(
        encoding="utf-8"
    )
    for func in (population, tuning):
        text = func(DATA)
        assert text == (DATA / f"{func.__name__}.svg").read_text(encoding="utf-8")
        assert ElementTree.fromstring(text).tag.endswith("svg")
