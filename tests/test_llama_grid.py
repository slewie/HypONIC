import json
from dataclasses import asdict

import pytest

from benchmarks.llama_cpp import control, grid, protocol, report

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


def test_expanded_domain_preserves_original_and_default():
    data = mock_grid()
    small, base = grid.table(data, "short", 0)
    full, other = grid.table(data, "short", 0, expanded=True)
    assert base == other
    assert len(small) == 32 and len(full) == 48
    assert small.items() < full.items() and 63 in small
    assert {p % 8 for p in full.keys() - small.keys()} == {2, 4}
    pairs = [grid.short_pair(pair) for pair in grid.PAIRS]
    assert pairs[5:] == [(320, 320)] * 3
    assert len({pairs[p] for p in full if p < 8}) == 6
    with pytest.raises(ValueError, match="short"):
        grid.ids("long", expanded=True)


def test_control_checks_host_and_matched_order():
    host = grid.load()["machine"]
    data = json.loads((grid.ROOT / "control.json").read_text())
    assert control.render(data, host) == (grid.ROOT / "control.md").read_text(
        encoding="utf-8"
    )
    assert [r for _, p, r in control.schedule() if p == 28] == [0, 1, 1, 0]
    with pytest.raises(ValueError, match="host"):
        control.render(data, dict(host, threads=3))
    data["spec"]["orders"][2] = 0
    with pytest.raises(ValueError, match="protocol"):
        control.render(data, host)
    data["spec"] = control.spec(host)
    data["rows"].reverse()
    with pytest.raises(ValueError, match="schedule"):
        control.render(data, host)
