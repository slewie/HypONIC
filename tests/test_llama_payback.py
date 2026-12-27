import decimal
import json
import re
import subprocess
import sys
from shutil import copyfile
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

from benchmarks.llama_cpp import serving
from benchmarks.llama_cpp.payback import (
    acceptance,
    calibrate,
    holdout,
    live,
    observations,
    pricing,
    report,
    search,
)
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
    with pytest.raises(ValueError, match="Incomplete proposal pair"):
        search.decision([([one], 0)], 0)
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
    locked, data = holdout.load(observations.DATA)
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
    rows = list(acceptance.rows(data))
    acceptance.write_csv(tmp_path / "acceptance.csv", rows)
    assert (tmp_path / "acceptance.csv").read_text() == (
        observations.DATA / "acceptance.csv"
    ).read_text()
    assert "22.37" in acceptance.table(acceptance.groups(rows))

    assert "154.987 s" in report.collection_note(observations.DATA, locked)
    with pytest.raises(ValueError, match="Missing correction"):
        report.collection_note(tmp_path, locked)
    assert report.collection_note(tmp_path, dict(locked, session="fresh")) == ""
    (tmp_path / "correction.json").write_text(
        json.dumps(dict(corrected_digest="wrong"))
    )
    with pytest.raises(ValueError, match="Unrelated correction"):
        report.collection_note(tmp_path, locked)
    with pytest.raises(ValueError, match="Missing acceptance block"):
        acceptance.groups(rows[1:])
    for name in ("calibration.json", "search.json"):
        copyfile(observations.DATA / name, tmp_path / name)
    data["parent"] = "stale"
    (tmp_path / "holdout.json").write_text(
        json.dumps(dict(data=data, digest=s.digest(data)))
    )
    with pytest.raises(ValueError, match="Wrong predecessor"):
        holdout.load(tmp_path)


def test_failed_acceptance_processes_keep_their_costs():
    _, data = holdout.load(observations.DATA)
    bad, over, missing = data["runs"][:3]
    bad["wave"]["rows"][0]["answer"] = ""
    over["vram"] = s.VRAM_MIB + 1
    missing.update(status="memory", ram=None, vram=None)
    records = list(acceptance.rows(data))
    assert [r["result"] for r in records[:3]] == ["answer", "memory", "memory"]
    assert records[0]["correct"] == 31 and records[0]["end_p95_ms"] is None
    assert (
        records[2]["correct"] == records[2]["answered"] == 32
        and records[2]["correct_per_second"] > 0
        and records[2]["wall_ms"] == missing["wall"]
    )
    assert "5/6" in acceptance.table(acceptance.groups(records))
    del missing["wave"]
    blank = list(acceptance.rows(data))[2]
    assert blank["correct"] is None and blank["unobserved"] == 32
    assert (
        blank["answered"] == blank["errors"] == 0
        and blank["correct_per_second"] is None
    )
    assert "0 / 32" in acceptance.table(acceptance.groups(acceptance.rows(data)))


def test_payback_requires_consistency_and_recovers_whole_windows():
    base = [100] * s.BLOCKS
    assert pricing.break_even(60, 20) == 3 and pricing.break_even(60.01, 20) == 4
    assert pricing.break_even(0, 0) is None and pricing.break_even(0, -1) is None
    good = pricing.compare(base, [80] * s.BLOCKS, 60, 0.08)
    assert good["switch"] and good["average"] == pytest.approx(0.14)
    outlier = pricing.compare(base, [90] * 5 + [50], 40, 0.08)
    assert outlier["average"] > 0.08 and not outlier["switch"]
    loss = pricing.compare(base, [70] * 5 + [101], 0, 0.08)
    assert min(loss["dropped"]) > 0.08 and not loss["switch"]
    assert loss["individual"][-1] is None
    with pytest.raises(ValueError, match="Incomplete"):
        pricing.compare(base, base[1:], 0, 0)


def test_deployment_cost_and_feasibility():
    locked, data = holdout.load(observations.DATA)
    by = acceptance.groups(acceptance.rows(data))
    plans = pricing.evaluate(locked, by)
    local = plans["local-calls"]
    # One launch with overlapping requests. First block, in milliseconds.
    assert pricing.window(by["primary"][0]) == pytest.approx(149983.975)
    assert pricing.window(by["id-11"][0]) == pytest.approx(151755.569)
    assert local["checks"]["primary"]["blocks"][0] == pytest.approx(
        -54662.5335 / 1499839.75
    )
    assert not local["switch"] and local["total"] == pytest.approx(1483.92, abs=0.005)
    for check in plans["random-calls"]["checks"].values():
        assert check["seconds"] == pytest.approx(-49.7708412)
        assert check["payback"] is None
    for row in by["id-11"]:
        row["wave_ms"] *= 0.5
    assert report.verdict(pricing.evaluate(locked, by)).startswith("Switch")
    by["id-11"][0]["result"] = "answer"
    assert "failed acceptance" in report.verdict(pricing.evaluate(locked, by))
    by["control"][0]["result"] = "memory"
    invalid = pricing.evaluate(locked, by)
    assert all(not plan["checks"] for plan in invalid.values())
    assert "— | — |" in acceptance.table(
        by
    ) and "No eligible paired comparison" in report.sensitivity(invalid)
    price = next(pricing.prices(invalid, by))
    assert (
        price["result"] == "ok"
        and not price["path_eligible"]
        and price["total_ms"] is None
    )
    assert invalid["hand"]["total"] > 0 and invalid["random-time"]["total"] is None
    assert "feasible costs only" in report.verdict(invalid)
    for group in by.values():
        group[0]["result"] = "answer"
    assert report.verdict(pricing.evaluate(locked, by)).startswith("No setting")
    del by["control"]
    with pytest.raises(ValueError, match="Incomplete"):
        pricing.evaluate(locked, by)


def test_report_replays_without_optional_packages(tmp_path):
    cmd = [
        sys.executable,
        "-S",
        "-m",
        "benchmarks.llama_cpp.payback.report",
        "--out",
        str(tmp_path),
    ]
    subprocess.run(cmd, check=True, cwd=observations.DATA.parents[3])
    for name in ("acceptance.csv", "prices.csv", "results.md", "windows.svg"):
        assert (tmp_path / name).read_text(encoding="utf-8") == (
            observations.DATA / name
        ).read_text(encoding="utf-8")
    svg = ElementTree.parse(tmp_path / "windows.svg")
    assert len(svg.findall(".//{*}circle/{*}title")) == s.BLOCKS * 5
    result = subprocess.run(
        [*cmd, "--data", str(tmp_path)],
        cwd=observations.DATA.parents[3],
        capture_output=True,
    )
    assert result.returncode and b"No recommendation" in result.stderr


def test_cost_of_following_the_switch_rule():
    paths = {
        "default": dict(total=1200),
        pricing.PRIMARY: dict(switch=False, charge=7500, total=1100, label="id-11"),
    }
    assert "1,207.50 s" in report.decision_costs(paths)
    paths[pricing.PRIMARY].update(switch=True)
    assert "1,100.00 s" in report.decision_costs(paths)
    paths[pricing.PRIMARY].update(total=None, switch=False)
    assert "1,207.50 s" in report.decision_costs(paths)
    paths["default"]["total"] = None
    assert "ineligible" in report.decision_costs(paths)


def test_stage_charges_survive_multiple_restarts(tmp_path, monkeypatch):
    ticks = 0
    save = live.measure.save

    def write(*args):
        nonlocal ticks
        ticks += 50_000_000
        save(*args)

    def setup(_):
        nonlocal ticks
        ticks += 10_000_000_000
        return {"protocol": "frozen"}

    def process(*args):
        nonlocal ticks
        ticks += 1_000_000_000
        return dict(status="timeout", wall=1000)

    monkeypatch.setattr(live, "clock", lambda: ticks)
    monkeypatch.setattr(live, "identity", setup)
    monkeypatch.setattr(
        live.environment, "hardware", lambda: {"device_hash": "fixture"}
    )
    monkeypatch.setattr(live.measure, "save", write)
    monkeypatch.setattr(live, "execute", process)
    args = SimpleNamespace(out=tmp_path)
    session = live.Session(args, None, "calibration", None)
    r = session.attempt(0, "primary", s.BASE)
    assert r["journal"] == 100
    batch = session.root / "pair.json"
    assert session.commit(batch, {}, ticks, 20) == 70
    first = session.setup
    for _ in range(7):
        session = live.Session(args, None, "calibration", None)
        assert session.setup == first and session.charge(batch) == 70
        assert session.attempt(0, "primary", s.BASE) == r
    with pytest.raises(ValueError, match="time limit"):
        session.attempt(0, "control", s.BASE)
    assert ticks < 120 * 10**9
    with pytest.raises(ValueError, match="time limit"):
        for _ in range(6):
            live.Session(args, None, "calibration", None)
    assert not (tmp_path / "calibration.json").exists()


def test_search_resume_preserves_paid_batches(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    monkeypatch.setattr(live, "identity", lambda _: {"protocol": "frozen"})
    monkeypatch.setattr(
        live.environment, "hardware", lambda: {"device_hash": "fixture"}
    )
    calls = []

    def process(*args):
        calls.append(1)
        return dict(status="server", wall=0.01)

    monkeypatch.setattr(live, "execute", process)
    args = SimpleNamespace(out=tmp_path)
    first = live.Session(args, None, "search", None)
    first_batches = search.execute(first)
    second = live.Session(args, None, "search", None)
    assert search.execute(second) == first_batches
    assert second.runs == first.runs and len(calls) == 24
    assert second.finish()["elapsed"] >= first.setup + sum(
        x["wall"] + x["journal"] for x in first.runs
    )
    data = search.load(observations.DATA)
    data["elapsed"] = sum(
        x["cost"] - data["setup"]
        for k, x in data["choices"].items()
        if k.endswith("-calls")
    )
    monkeypatch.setattr(search, "read", lambda *args: data)
    with pytest.raises(ValueError, match="Impossible charges"):
        search.load(observations.DATA)


def test_corrected_archive_requires_original_charges_and_proposals(tmp_path):
    locked = search.load(observations.DATA)
    for name in ("calibration.json", "search.json", "holdout.json", "correction.json"):
        copyfile(observations.DATA / name, tmp_path / name)
    with pytest.raises(ValueError, match="Missing first pass"):
        report.generate(tmp_path, tmp_path / "out")
    correction = tmp_path / "correction.json"
    first = tmp_path / "first_pass.json"
    copyfile(observations.DATA / first.name, first)
    with pytest.raises(ValueError, match="Unrelated"):
        report.collection_note(tmp_path, dict(locked, session="fresh"))
    obj = json.loads(correction.read_text())
    obj["discarded"][0]["wall"] = 1
    correction.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="Changed correction"):
        report.generate(tmp_path, tmp_path / "out")
    copyfile(observations.DATA / correction.name, correction)
    obj = json.loads(first.read_text())
    obj["batches"][-1]["proposal"]["ids"][1] = 0
    first.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="First pass mismatch"):
        report.generate(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_comparison_distinguishes_starts_replacements_and_paid_calls():
    locked = search.load(observations.DATA)
    text = report.comparison(locked)
    assert "4 direct proposals and 2 uniform" in text
    assert "23 → 5, 20 → 2" in text and "No adaptive" in text
    assert "1,862.81" in text and "1,460.68" in text
    locked["session"] = "fresh"
    locked["choices"]["local-time"] = locked["choices"]["local-calls"]
    text = report.comparison(locked)
    assert "No adaptive" not in text and "27.5%" not in text


def test_strict_client_clocks_and_memory_samples():
    _, data = holdout.load(observations.DATA)
    r = data["runs"][0]
    for count in (1, 0, 2.1, True):
        with pytest.raises(ValueError, match="memory samples"):
            observations.stats(dict(r, samples=count))
    event = r["wave"]["rows"][2]
    original = event["queued"]
    event["queued"] = event["sent"]
    with pytest.raises(ValueError, match="client clock"):
        observations.stats(r)
    event.update(queued=original, error="transport")
    del event["answer"]
    row = next(acceptance.rows(data))
    assert row["correct"] == row["answered"] == 31
    assert row["errors"] == 1 and row["unobserved"] == 0 and row["result"] != "ok"


def test_exact_costs_at_one_nanosecond_boundaries():
    gain = 5000.0004
    price = 35000.0028
    for delta, n in ((-0.000001, 7), (0, 7), (0.000001, 8)):
        assert pricing.break_even(price + delta, gain) == n
        outcome = pricing.compare([10000.0004] * 6, [5000] * 6, price + delta, 0)
        assert outcome["payback"] == n and outcome["individual"] == [n] * 6
    # Mean gain is 1/6 of a tick. Rounding the mean first would discard it.
    assert pricing.compare([1] * 6, [1] * 5 + [0.999999], 0.000001, 0)["payback"] == 6
    for setup in (18000, 18000.000001, 18100):
        result = search.decision([], setup, 18000)
        assert result["exhausted"] == "setup" and result["cost"] == 18000
        assert result["keep"] and not result["ids"]


def test_equal_deadline_keeps_only_complete_pairs():
    rows = search.load(observations.DATA)["runs"][:2]

    total = (
        sum(round(r["wall"] * 1e6) + round(r["journal"] * 1e6) for r in rows) + 300000
    )
    exact = float(decimal.Decimal(total) / 1000000)
    pairs = [(rows, 0.2)]
    result = search.decision(pairs, 0.1, exact - 0.000001)
    assert result["exhausted"] == "first pair" and result["cost"] == 0.1
    for cap in (exact, exact + 0.000001):
        paid = search.decision(pairs, 0.1, cap)
        assert paid["cost"] == exact and paid["ids"] == [23, 10]


def test_validation_scopes_and_order_pairs_do_not_change_selection():
    locked, data = holdout.load(observations.DATA)
    by = acceptance.groups(acceptance.rows(data))
    plans = pricing.evaluate(locked, by)
    setup = calibrate.load(observations.DATA)["elapsed"]
    cases = pricing.scenarios(plans, by, setup, data)
    assert [r["primary"]["payback"] for r in cases] == [4, 8, 14, 19]
    assert [r["control"]["payback"] for r in cases] == [5, 9, 16, 22]
    assert cases[2]["policy"] == pytest.approx(
        plans["default"]["total"] + cases[2]["charge"]
    )
    assert cases[2]["primary"]["seconds"] == pytest.approx(-34.6849, abs=0.0001)
    assert cases[2]["control"]["seconds"] == pytest.approx(-47.3191, abs=0.0001)
    assert cases[2]["charge"] == pytest.approx(
        (36946.5935 + setup + 56079.4) / 1000, abs=0.0001
    )
    assert pricing.drop_pairs([1, 1, 2, 2, 3, 3]) == [2.5, 2, 1.5]
    summary = report.robustness(plans, by, cases)
    assert "+57.67 ms" in summary and "+1.93% to +4.18%" in summary
    assert not plans[pricing.PRIMARY]["switch"]
    by["control"][0]["result"] = "memory"
    assert not pricing.scenarios(pricing.evaluate(locked, by), by, setup, data)
    by["control"][0]["result"] = "ok"
    locked["choices"][pricing.PRIMARY] = locked["choices"]["random-calls"]
    del by["id-11"]
    assert not pricing.scenarios(pricing.evaluate(locked, by), by, setup, data)
