import json
import subprocess
import sys
from argparse import Namespace
from unittest.mock import Mock

import pytest

from benchmarks.llama_cpp import report, serving

pytestmark = pytest.mark.unit


def reference():
    return json.loads((report.ROOT / "serving.json").read_text(encoding="utf-8"))


def test_cli_without_gpu_or_site_packages(tmp_path):
    (tmp_path / "serving.json").write_bytes((report.ROOT / "serving.json").read_bytes())
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "benchmarks.llama_cpp.serving",
            "replay",
            "--out",
            tmp_path,
        ],
        cwd=report.ROOT.parents[1],
        check=True,
        timeout=15,
    )
    assert (tmp_path / "serving.md").read_text(encoding="utf-8") == (
        report.ROOT / "serving.md"
    ).read_text(encoding="utf-8")


def test_replay_checks_each_round_and_all_answers():
    data = reference()
    assert serving.render(data) == (report.ROOT / "serving.md").read_text(
        encoding="utf-8"
    )
    assert serving.p95(range(1, 25)) == 23
    run = data["runs"][0]
    point = run["point"]
    assert serving.summarize(data)[point]["eligible"]
    run["rows"][0]["answer"] = "000000"
    scored = serving.summarize(data)[point]
    assert not scored["eligible"] and scored["correct"] == 71
    run["rows"].reverse()
    with pytest.raises(ValueError, match="Invalid run"):
        serving.render(data)


def test_constraints_bind_even_with_a_good_median():
    data = reference()
    a, b, c = data["runs"][:3]
    a["ram"] = serving.RAM + 1
    b["vram"] = serving.VRAM + 1
    for r in c["rows"][:2]:
        r["ttft_ms"], r["elapsed_ms"] = serving.P95_MS + 1, serving.P95_MS + 2
    results = serving.summarize(data)
    assert all(not results[run["point"]]["eligible"] for run in (a, b, c))
    a["rows"][0]["generated"] = serving.LIMIT + 1
    with pytest.raises(ValueError, match="token counts"):
        serving.render(data)


def test_stream_requires_uncached_complete_tokens(monkeypatch):
    def events(cached=0):
        yield b": heartbeat\n"
        for text in ("", "017", "234"):
            yield b"data: " + json.dumps(dict(content=text, stop=False)).encode()
        final = dict(
            content="",
            stop=True,
            stop_type="eos",
            truncated=False,
            tokens_evaluated=60,
            tokens_predicted=7,
            timings=dict(prompt_n=60, predicted_n=7, cache_n=cached),
        )
        yield b"data: " + json.dumps(final).encode()

    clock = iter([1.0, 1.02, 1.03, 1.04] * 3)
    monkeypatch.setattr(serving.time, "perf_counter", lambda: next(clock))
    result = serving.stream(events(), 1)
    assert result["answer"] == "017234"
    assert result["ttft_ms"] == pytest.approx(20)
    assert result["elapsed_ms"] == pytest.approx(40)
    with pytest.raises(ValueError, match="cached"):
        serving.stream(events(cached=1), 1)
    with pytest.raises(ValueError, match="Missing final"):
        serving.stream(list(events())[:-1], 1)


def test_server_timeout_reaps_its_child(tmp_path, monkeypatch):
    child = Mock(pid=42)
    child.poll.return_value = None
    child.wait.side_effect = [subprocess.TimeoutExpired("server", 5), 0]
    peaks = Mock()
    spawn = Mock(return_value=child)
    monkeypatch.setattr(serving.subprocess, "Popen", spawn)
    ready = serving.wait_ready
    monkeypatch.setattr(serving, "wait_ready", Mock(side_effect=TimeoutError))
    monkeypatch.setenv("LLAMA_ARG_HOST", "0.0.0.0")
    args = Namespace(server="server", model="model")
    with (
        pytest.raises(TimeoutError),
        serving.server(args, tmp_path / "server.log", None, peaks),
    ):
        pytest.fail("No work before readiness")
    peaks.stop.assert_called_once()
    child.terminate.assert_called_once()
    child.kill.assert_called_once()
    assert child.wait.call_count == 2
    assert "LLAMA_ARG_HOST" not in spawn.call_args.kwargs["env"]
    assert "127.0.0.1" in spawn.call_args.args[0]
    with pytest.raises(TimeoutError):
        ready(child, 1234, timeout=0)


def test_resolved_settings_are_part_of_the_protocol(monkeypatch, tmp_path):
    data = reference()
    host = data["machine"]
    session = Namespace(root=tmp_path, manifest={"machine": host})
    record = data["runs"][0]
    seed, p = record["seed"], record["point"]
    order = [r["index"] for r in record["rows"]]
    folder = tmp_path / f"server-{seed}-{p}"
    folder.mkdir()
    (folder / "result.json").write_text(json.dumps(record))
    (folder / "started.json").write_text(
        json.dumps(dict(seed=seed, point=p, order=order, options=["old"]))
    )
    with pytest.raises(ValueError, match="request changed"):
        serving.run(session, seed, p, order, [])
    monkeypatch.setattr(serving.grid, "PAIRS", tuple(reversed(serving.grid.PAIRS)))
    with pytest.raises(ValueError, match="protocol"):
        serving.render(data)
    data["design"]["protocol"] = "serving-v1"
    with pytest.raises(ValueError, match="Legacy"):
        serving.render(data)
