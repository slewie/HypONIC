from pathlib import Path

import pytest

from benchmarks.gpu.analysis import summary
from benchmarks.gpu.profile_report import checked
from benchmarks.gpu.provenance import load_series

pytestmark = pytest.mark.integration
DATA = Path(__file__).parents[1] / "benchmarks" / "gpu" / "data"


@pytest.mark.parametrize(
    "field,bad,reason",
    [
        ("builds", -1, "build count"),
        ("disk_hits", 1, "cache hit"),
        ("first_ms", 1e6, "duration"),
        ("elapsed_ms", 0, "clock"),
        ("peak_bytes", 2**40, "Memory"),
        ("origin", "duplicate", "proposal"),
        ("host_us", [True] * 7, "samples"),
    ],
)
def test_one_broken_cost_or_origin(field, bad, reason):
    data = load_series(DATA, "source", "small")
    first = data["runs"][0]["trials"][0]
    assert first[field] != bad
    first[field] = bad
    with pytest.raises(ValueError, match=reason):
        summary(data, "small")


def test_replay_rejects_unissued_legal_tile_and_wrong_cache_mode():
    data = load_series(DATA, "source", "small")
    r = next(r for r in data["runs"] if r["method"] == "tpe")
    t = next(t for t in r["trials"] if t["tile"] != r["winner"])
    t["tile"] = min(set(range(16)) - {t["tile"] for t in r["trials"]})
    with pytest.raises(ValueError, match="proposal"):
        summary(data, "small")
    data = load_series(DATA, "source", "small")
    for run in data["runs"]:
        run["mode"] = "cold" if run["mode"] == "warm" else "warm"
    with pytest.raises(ValueError, match="build count"):
        summary(data, "small")


@pytest.mark.parametrize("field", ["score", "trajectory"])
def test_negative_loss(field):
    data = load_series(DATA, "population")
    r = next(r for r in data if not r["first"])
    if field == "score":
        r["score"] = -1.0
    else:
        r["checkpoints"][-1][1] = -1.0
    with pytest.raises(ValueError, match="Invalid run|trajectory"):
        checked(data)
