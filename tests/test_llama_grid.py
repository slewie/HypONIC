import json
from dataclasses import asdict

import pytest

from benchmarks.llama_cpp import grid, protocol, report

pytestmark = pytest.mark.unit


def mock_grid():
    rows = [
        dict(
            point=p,
            repeat=k,
            ms=[200 + p, 300 + p],
            ram=800,
            vram=950 if p < 4 else 820,
            wall_s=1,
            cost_s=2,
        )
        for k, p in grid.schedule()
    ]
    return dict(
        machine=dict(model="Test", gpu="GPU", build="test", backend="CUDA", threads=8),
        spec=json.loads(json.dumps(grid.design())),
        rows=rows,
    )


def test_separate_domains_cover_default_without_effective_duplicates():
    configs = grid.settings(8)
    for task, limit in (("short", 320), ("long", 2064)):
        effective = {
            (c.threads, min(limit, c.batch), min(limit, c.ubatch), c.layers, c.flash)
            for c in (configs[i] for i in grid.ids(task))
        }
        assert (8, min(limit, 2048), min(limit, 512), 25, "on") in effective
        assert len(effective) == len(grid.ids(task))
    assert len(set(grid.settings(2))) == 64
    assert asdict(configs[63]) == dict(
        threads=8, batch=2048, ubatch=512, layers=25, flash="on"
    )
    assert len(protocol.grid()) == 96


def test_cap_changes_selection_and_can_reject_every_setting():
    data = mock_grid()
    grid.validate(data)
    assert grid.winner(grid.table(data, "long", 0)[0]) == 0
    times, control = grid.table(data, "limited", 0)
    assert control is None and grid.winner(times) == 4
    for r in data["rows"]:
        r["vram"] = 1000
    assert grid.winner(grid.table(data, "limited", 0)[0]) is None
    assert "| limited | 0 / 0 |" in grid.render(data)
    data["rows"].pop()
    with pytest.raises(ValueError, match="reordered"):
        grid.validate(data)


def test_saved_grid():
    data = grid.load()
    assert grid.render(data) == (report.ROOT / "grid.md").read_text(encoding="utf-8")
    times, _ = grid.table(data, "limited", 0)
    assert 0 < sum(x is None for x in times.values()) < 64
    data["spec"]["cap"] += 1
    with pytest.raises(ValueError, match="Incompatible"):
        grid.validate(data)
