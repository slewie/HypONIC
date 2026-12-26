import re

import pytest

from benchmarks.llama_cpp.payback import scenario as s

pytestmark = pytest.mark.integration


def test_disjoint_orders_and_distinct_settings():
    seen = set()
    for stage in s.ROOTS:
        for block in range(s.BLOCKS if stage == "holdout" else 1):
            items = s.documents(stage, block)
            assert items == s.documents(stage, block)
            assert len(items) == (2 if stage == "warm" else 32)
            for x in items:
                assert re.findall(r"\b\d{8}\b", x["text"]) == [x["answer"]]
                assert x["answer"] not in seen
                seen.add(x["answer"])
                assert s.payload(x["text"])["cache_prompt"] is False
    options = s.design(8)["options"]
    assert len(set(map(tuple, options))) == len(s.POINTS) == 24
    assert s.setting(s.BASE, 8) is None and s.setting(s.HAND, 8).batch == 256


def test_stream_requires_complete_nonblank_content(monkeypatch):
    import json

    from benchmarks.llama_cpp.payback import live

    def line(**changes):
        event = dict(
            content="",
            stop=True,
            tokens_evaluated=98,
            tokens_predicted=9,
            truncated=False,
            stop_type="eos",
            timings=dict(cache_n=0, prompt_n=98, predicted_n=9),
        )
        return b"data: " + json.dumps(dict(event, **changes)).encode()

    ticks = iter([10, 20, 30])
    monkeypatch.setattr(live, "ms", lambda start: next(ticks))
    head = [line(stop=False), line(content=" ", stop=False)]
    assert live.parse(head + [line(content="12345678")], 0)["first"] == 10
    for events in [
        head,
        head + [line()],
        [line(content="12345678", truncated=True)],
        [line(content="12345678", stop_type="limit")],
    ]:
        with pytest.raises(ValueError):
            live.parse(events, 0)


def test_failed_request_cannot_look_fast(monkeypatch):
    from benchmarks.llama_cpp.payback import live, observations

    items = [dict(text="note", answer="12345678")]

    def timeout(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(live, "HTTPConnection", timeout)
    row = live.send(1, "key", live.clock(), 0, 0, items[0])
    assert row["error"] == "timeout"
    wave = dict(ms=row["end"] + 1, rows=[row])
    assert observations.wave_stats(wave, items)["first"] is None
    bad = dict(
        index=0, queued=0, sent=1, first=2, end=3, answer="123", prompt=100, generated=3
    )
    result = observations.wave_stats(dict(ms=4, rows=[bad]), items)
    assert result["rate"] == 0 and result["end"] is None
    with pytest.raises(ValueError, match="clock"):
        observations.wave_stats(dict(ms=1, rows=[bad]), items)


def test_calibration_reference_and_changed_inputs():
    from benchmarks.llama_cpp.payback import calibrate, observations

    data = calibrate.load(observations.DATA)
    first = data["runs"][0]
    assert observations.stats(first)["rate"] == pytest.approx(32000 / 1532.1778)
    assert data["calibration"]["gaps"][0] == pytest.approx(
        (1623.6312 - 1532.1778) / 1532.1778
    )
    assert data["calibration"]["margin"] == pytest.approx(0.08100597664)
    first["key"]["inputs"] = "other"
    with pytest.raises(ValueError, match="inputs"):
        observations.stats(first)


def test_partial_pair_resume_and_unknown_reservation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from benchmarks.llama_cpp.payback import live, search

    args = SimpleNamespace(out=tmp_path)
    monkeypatch.setattr(live, "identity", lambda _: {"protocol": "p"})
    monkeypatch.setattr(live.environment, "hardware", lambda: {"device_hash": "gpu"})
    calls = []

    def failed(*args):
        calls.append(1)
        return dict(status="timeout", wall=0.1)

    monkeypatch.setattr(live, "execute", failed)

    def session():
        return live.Session(args, None, "search", None)

    interrupted = session()
    one = interrupted.attempt(0, "trial-a", s.BASE)
    resumed = session()
    assert resumed.attempt(0, "trial-a", s.BASE) == one and len(calls) == 1
    two = resumed.attempt(0, "trial-b", s.HAND)
    assert len(calls) == 2
    price = sum(r["wall"] + r["journal"] for r in [one, two]) + 5
    charged = search.decision([([one, two], 5)], 0)
    assert charged["cost"] == pytest.approx(price)
    assert charged["eligible"] == 0 and charged["keep"] and charged["choice"] is None
    assert not search.decision([([one, two], 5)], 0, price - 0.01)["ids"]
    with pytest.raises(ValueError, match="Changed replay"):
        session().attempt(0, "trial-a", s.HAND)

    def crash(*args):
        raise InterruptedError

    monkeypatch.setattr(live, "execute", crash)
    with pytest.raises(InterruptedError):
        resumed.attempt(0, "trial-c", 1)
    resumed.runs = resumed.runs[:2]
    with pytest.raises(ValueError, match="Unresolved"):
        resumed.attempt(0, "trial-c", 1)
    monkeypatch.setattr(live, "identity", lambda _: {"protocol": "other"})
    with pytest.raises(ValueError, match="Changed device"):
        session()


def test_disabled_attention_requires_matching_server_log():
    from benchmarks.llama_cpp import serving

    host = dict(threads=8, gpu="GPU")
    log = (
        "using device CUDA0 (GPU)\noffloaded 25/25 layers to GPU\nn_threads = 8 "
        "\nn_slots = 2, n_ctx_slot = 2048\nflash_attn = disabled\nn_batch = 64\nn_ubatch = 64\n"
    )
    serving.verify(log, s.POINTS[18], host)
    with pytest.raises(ValueError, match="flash_attn"):
        serving.verify(log.replace("disabled", "enabled"), s.POINTS[18], host)
    with pytest.raises(ValueError, match="flash_attn"):
        serving.verify(log, s.POINTS[21], host)


def test_frozen_search_and_duplicate_repair():
    from benchmarks.llama_cpp.payback import observations, search

    data = search.load(observations.DATA)
    for method in s.METHODS:
        full = data["choices"][method + "-calls"]
        timed = data["choices"][method + "-time"]
        assert full["ids"][:2] == [s.BASE, s.HAND]
        assert len(set(full["ids"])) == s.BUDGET
        assert full["ids"][: len(timed["ids"])] == timed["ids"]
        assert timed["cost"] <= s.DEADLINE_MS
    assert data["choices"]["local-calls"]["choice"] == 11
    tpe = next(b for b in data["batches"] if b["method"] == "tpe" and b["batch"] == 1)
    assert tpe["proposal"]["ids"][0] == 5 and tpe["proposal"]["tpe"][0] == [23, 3]
    tpe["proposal"]["tpe"][0][1] = 2
    with pytest.raises(ValueError, match="Optuna"):
        search.selections(data)


def test_acceptance_blocks_are_paired_and_bound_to_selection(tmp_path):
    import json
    from shutil import copyfile

    from benchmarks.llama_cpp.payback import acceptance as a
    from benchmarks.llama_cpp.payback import holdout
    from benchmarks.llama_cpp.payback import observations as o

    locked, data = holdout.load(o.DATA)
    keys = [r["key"] for r in data["runs"]]
    blocks = [[k for k in keys if k["block"] == b] for b in range(s.BLOCKS)]
    for b, group in enumerate(blocks):
        assert len({k["inputs"] for k in group}) == 1
        ids = [k["point"] for k in group]
        assert ids.count(s.BASE) == 2 and len(set(ids)) == len(ids) - 1
        if b % 2:
            assert [k["label"] for k in group] == [
                k["label"] for k in reversed(blocks[b - 1])
            ]
    assert len({k["inputs"] for k in keys}) == s.BLOCKS
    paths = dict(locked["choices"], another=locked["choices"]["local-calls"])
    assert len(list(holdout.schedule(paths))) == len(keys) == 30
    rows = list(a.rows(data))
    a.write_csv(tmp_path / "acceptance.csv", rows)
    assert (tmp_path / "acceptance.csv").read_text() == (
        o.DATA / "acceptance.csv"
    ).read_text()
    assert "22.37" in a.table(a.groups(rows))
    with pytest.raises(ValueError, match="Missing acceptance block"):
        a.groups(rows[1:])
    for name in ("calibration.json", "search.json"):
        copyfile(o.DATA / name, tmp_path / name)
    data["parent"] = "stale"
    (tmp_path / "holdout.json").write_text(
        json.dumps(dict(data=data, digest=s.digest(data)))
    )
    with pytest.raises(ValueError, match="Wrong predecessor"):
        holdout.load(tmp_path)


def test_failed_acceptance_processes_keep_their_costs():
    from benchmarks.llama_cpp.payback import acceptance as a
    from benchmarks.llama_cpp.payback import holdout
    from benchmarks.llama_cpp.payback import observations as o

    _, data = holdout.load(o.DATA)
    bad, over, missing = data["runs"][:3]
    bad["wave"]["rows"][0]["answer"] = ""
    over["vram"] = s.VRAM_MIB + 1
    missing.update(status="memory", ram=None, vram=None)
    records = list(a.rows(data))
    assert [r["result"] for r in records[:3]] == ["answer", "memory", "memory"]
    assert records[0]["correct"] == 31 and records[0]["end_p95_ms"] is None
    assert (
        records[2]["correct_per_second"] == 0
        and records[2]["wall_ms"] == missing["wall"]
    )
    assert "5/6" in a.table(a.groups(records))
