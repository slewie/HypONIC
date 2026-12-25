import json
import sqlite3
import sys
from argparse import Namespace

import pytest

from benchmarks.llama_cpp import measure, protocol, runner


@pytest.mark.parametrize(
    "code,timeout,log,status",
    [
        (1, False, "CUDA error: out of memory", "oom"),
        (-11, False, "segmentation fault", "crash"),
        (-9, True, "", "timeout"),
        (0, False, "", "parse_error"),
    ],
)
@pytest.mark.unit
def test_failure_classification(code, timeout, log, status):
    result = measure.classify(
        dict(exit_code=code, timed_out=timeout), "", log, runner.SHORT, None, None, None
    )
    assert result["status"] == status


@pytest.mark.unit
def test_device_exclusion_and_release(tmp_path):
    lock = tmp_path / "lock"
    with measure.exclusive(lock):
        with pytest.raises(sqlite3.OperationalError), measure.exclusive(lock):
            pytest.fail("overlapping device access")
    with measure.exclusive(lock):
        assert measure.wait_release(lambda: 1128, 1000, 0)
        assert not measure.wait_release(lambda: 1129, 1000, 0)
        assert not measure.wait_release(lambda: None, 1000, 0)


@pytest.mark.integration
def test_timeout_reaps_process_and_retains_logs(tmp_path):
    root = tmp_path / "raw"
    meta = runner.execute(
        [sys.executable, "-c", "import time; time.sleep(20)"], root, timeout=0.1
    )
    assert meta["timed_out"] and meta["exit_code"] is not None
    assert (root / "stderr.log").exists()
    assert json.loads((root / "process.json").read_text()) == meta


@pytest.mark.unit
def test_resume_preserves_cost_and_refuses_unresolved(tmp_path, monkeypatch):
    args = Namespace(
        out=tmp_path / "run", bench=tmp_path / "fake", model=tmp_path / "model"
    )
    monkeypatch.setattr(measure.environment, "describe", lambda *a: {"machine": {}})
    args.bench.touch()
    args.model.touch()
    monkeypatch.setattr(protocol, "preflight", lambda *a: set())
    monkeypatch.setattr(runner, "command", lambda *a, **k: [])
    calls = []

    def execute(cmd, raw, observer, timeout):
        calls.append(raw)
        raw.mkdir()
        (raw / "raw.jsonl").touch()
        (raw / "stderr.log").write_text("bad_alloc")
        return dict(wall_s=1e-6, exit_code=1, timed_out=False)

    monkeypatch.setattr(runner, "execute", execute)
    first = measure.Session(args, lambda: 100).measure("a")
    session = measure.Session(args, lambda: 100)
    assert first["status"] == "oom" and first == session.measure("a")
    assert len(calls) == 1
    saved = args.out / "a" / "result.json"
    measure.save(saved, dict(first, wall_s=first["cost_s"] + 1))
    with pytest.raises(ValueError, match="wall_s"):
        session.measure("a")
    measure.save(saved, first)
    with pytest.raises(ValueError, match="changed"):
        session.measure("a", protocol.grid()[0])
    session.measure("b")
    assert len(calls) == 2
    (args.out / "b" / "result.json").unlink()
    with pytest.raises(RuntimeError, match="Unresolved"):
        measure.Session(args, lambda: 100)
    assert len(calls) == 2


@pytest.mark.unit
def test_control_noise_and_failures():
    good = dict(status="ok", tg=350)
    assert not measure.control_summary([good, good])["unstable"]
    assert measure.control_summary([good, dict(status="ok", tg=410)])["unstable"]
    assert measure.control_summary([good, dict(status="unknown_memory")])["unstable"]
    assert measure.control_summary([])["unstable"]


@pytest.mark.unit
def test_manifest_covers_runtime_and_experiment(tmp_path):
    env = measure.environment
    lib = tmp_path / "backend.dll"
    lib.write_bytes(b"first")
    libs = env.libraries(tmp_path)
    lib.write_bytes(b"second")
    assert libs != env.libraries(tmp_path)
    root = tmp_path / "run"
    root.mkdir()
    original = {
        "machine": {"gpu": "Test", "threads": 6, "cpu": "cpu"},
        "binary": "x",
        "driver": "10",
        "libraries": libs,
        "model": "y",
        "grid": [1],
        "experiment": {"budget": (1, 2)},
    }
    env.bind(root, original, measure.save)
    env.bind(root, original, measure.save)
    assert env.machine(root) == original["machine"]
    for field in original:
        with pytest.raises(ValueError, match="changed"):
            env.bind(root, {**original, field: "different"}, measure.save)
    (root / "manifest.json").unlink()
    (root / "existing").touch()
    with pytest.raises(ValueError, match="Missing manifest"):
        env.bind(root, original, measure.save)


@pytest.mark.unit
def test_reject_mixed_host_and_default_threads(monkeypatch):
    info = dict(threads=6, gpu="GPU A", cpu="cpu")
    row = dict(n_threads=6, backends="CUDA", gpu_info="GPU A", cpu_info="cpu  ")
    protocol.verify_host([row], info, None)
    for change in (
        dict(n_threads=123),
        dict(gpu_info="GPU B"),
        dict(cpu_info="other"),
        dict(backends="Vulkan"),
    ):
        with pytest.raises(ValueError, match="Device"):
            protocol.verify_host([row, {**row, **change}], info, None)
    env = measure.environment
    monkeypatch.setattr(
        env.subprocess,
        "run",
        lambda *a, **kw: env.subprocess.CompletedProcess([], 0, b"build 999", b""),
    )
    with pytest.raises(ValueError, match="b13368"):
        env.binary_version("fake")


@pytest.mark.unit
def test_invalid_times_cannot_enter_the_ledger():
    record = dict(cost_s=2, wall_s=1, steady_s=0.6)
    for value in (0, -1, None, True, float("inf"), float("nan"), "one"):
        for field in record:
            if field == "steady_s" and value is None:
                continue
            with pytest.raises(ValueError, match="example"):
                protocol.validate_cost({**record, field: value}, "example")
    with pytest.raises(ValueError, match="wall_s"):
        protocol.validate_cost(dict(record, cost_s=0.9), "example")
