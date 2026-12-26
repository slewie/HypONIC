import json
from types import SimpleNamespace

import pytest

from benchmarks.llama_cpp import joint, report, runner

pytestmark = pytest.mark.unit


def test_pg_command_and_duration(tmp_path):
    model = tmp_path / "model.gguf"
    model.touch()
    session = SimpleNamespace(
        args=SimpleNamespace(bench=tmp_path / "bench", model=model), flags=set()
    )
    with pytest.raises(ValueError, match="combined"):
        joint.job(session, joint.PROFILES, [])
    session.flags = {
        "-pg",
        "--model",
        "--device",
        "--offline",
        "--n-prompt",
        "--n-gen",
        "--n-depth",
        "--cache-type-k",
        "--cache-type-v",
        "--repetitions",
        "--output",
        "--verbose",
        "--progress",
    }
    cmd = joint.job(session, joint.PROFILES, [])
    assert cmd[-4:] == ["-pg", "256,64", "-pg", "1024,128"]
    assert cmd[cmd.index("--n-gen") + 1] == cmd[cmd.index("--n-prompt") + 1] == "0"
    row = dict(
        n_prompt=256,
        n_gen=64,
        n_depth=0,
        samples_ns=[200000000] * 3,
        samples_ts=[1600] * 3,
    )
    assert joint.durations([row], [runner.SHORT]) == [200]
    with pytest.raises(ValueError):
        joint.durations([row], joint.PROFILES)
    with pytest.raises(ValueError):
        joint.durations([dict(row, n_gen=0)], [runner.SHORT])


def test_combined_payback_and_panels():
    assert joint.break_even(2, 100, 97) == 667
    assert joint.break_even(2, 100, 100) is None
    assert joint.break_even(2, 100, 120) is None
    rows = [
        dict(
            point=-1,
            repeat=i,
            ms=[10 + i, 20 + i],
            wall_s=1,
            cost_s=2,
            ram=800,
            vram=900,
        )
        for i in range(3)
    ]
    assert joint.panel(rows, set(), 3, 2) == {-1: [11, 21]}
    for bad in [
        rows[:-1],
        rows + [rows[0]],
        [dict(r, ram=None) for r in rows],
        [dict(r, ms=[0, 5]) for r in rows],
    ]:
        with pytest.raises(ValueError):
            joint.panel(bad, set(), 3, 2)


def test_combined_report_matches_selected_candidates():
    root = report.ROOT
    data = json.loads((root / "joint.json").read_text())
    assert joint.render(data, root) == (root / "joint.md").read_text(encoding="utf-8")
    data["spec"]["source"] = {}
    with pytest.raises(ValueError, match="changed"):
        joint.render(data, root)


def test_replay_checks_machine_rounds_and_order():
    root = report.ROOT
    data = json.loads((root / "joint.json").read_text())
    with pytest.raises(ValueError, match="gpu"):
        joint.render(dict(data, machine=dict(data["machine"], gpu="different")), root)
    for key in ("rounds", "seed", "protocol"):
        with pytest.raises(ValueError, match="protocol changed"):
            joint.render(dict(data, spec={**data["spec"], key: 0}), root)
    data["rows"].reverse()
    with pytest.raises(ValueError, match="order"):
        joint.render(data, root)
