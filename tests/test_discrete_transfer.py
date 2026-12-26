import json
from dataclasses import asdict

import pytest

from benchmarks.discrete import report, search, server
from benchmarks.discrete import transfer as t
from benchmarks.llama_cpp import environment, measure

pytestmark = pytest.mark.unit


def test_transfer_configuration_and_resume(tmp_path):
    settings = t.settings("smol", 8)
    assert len(set(settings)) == 24
    assert settings[-1].layers == 33 and t.settings("qwen", 8)[-1].layers == 29
    assert (
        settings[-1].threads,
        settings[-1].flash,
        settings[-1].batch,
        settings[-1].ubatch,
    ) == (8, "on", 2048, 512)
    for n in (1560, 224):
        effective = {
            (min(n, p.batch), min(n, p.ubatch), p.flash, p.threads, p.layers)
            for p in settings
        }
        assert len(effective) == 24
    assert asdict(settings[0])["layers"] == 32
    environment.bind(tmp_path, {"plan": t.PLAN, "name": "smol"}, measure.save)
    with pytest.raises(ValueError, match="changed"):
        environment.bind(tmp_path, {"plan": t.PLAN, "name": "qwen"}, measure.save)
    for seed in t.PLAN["pass_seeds"]:
        order = list(t.order(seed))
        assert order.count(-1) == 4 and sorted(i for i in order if i >= 0) == list(
            range(24)
        )


def test_choice_freeze_and_repeat_cost(tmp_path):
    first = [
        dict(id=p, status="ok", ms=[p + 1, 100 - p], vram=10, cost_s=1)
        for p in range(24)
    ]
    row = search.walk(
        t.PLAN["shape"],
        1000,
        "local",
        True,
        20,
        5,
        lambda p: t.observation(first[p], "limited", 10),
        constrained=True,
    )
    row["picks"] = [search.best(row, n) for n in (10, 20)]
    del row["observed"]
    assert row["picks"][1] == min(row["ids"])
    records = [first[p] for p in row["ids"]]
    report.validate_path(row, records, 10)
    path = tmp_path / "picks.json"
    t.locked(path, row)
    row["picks"][1] = None
    with pytest.raises(ValueError, match="Changed frozen"):
        t.locked(path, row)
    with pytest.raises(ValueError, match="shortlist"):
        report.validate_path(row, records, 10)
    with pytest.raises(ValueError, match="cost"):
        report.validate_path(dict(row, seconds=1), records, 10)
    for failure in ("oom", "unknown_memory", "timeout", "parse_error"):
        assert t.observation(dict(status=failure, cost_s=2), "long", 10) == (
            None,
            None,
            2,
        )


def test_server_corpus_and_schedule():
    assert len(server.corpus()) == 12
    data = {"live": [{"picks": [None, p]} for p in (1, 1, None, 5)]}
    runs = list(server.schedule(data))
    assert len(runs) == 9
    for block in t.PLAN["server_blocks"]:
        assert sorted(p for k, p, _ in runs if k == block) == [-1, 1, 5]
        assert len({tuple(seq) for k, _, seq in runs if k == block}) == 1


def test_replay_reference_and_detect_mixing():
    assert report.render() == (t.ROOT / "transfer.md").read_text(encoding="utf-8")
    data = report.load("smol")
    with pytest.raises(ValueError, match="model"):
        report.validate(data, "qwen")
    data["server"][0]["rows"][1]["index"] = 100
    with pytest.raises(ValueError, match="server"):
        report.validate(data, "smol")
    data = json.loads((t.ROOT / "qwen.json").read_bytes())
    data["pass0"].reverse()
    with pytest.raises(ValueError, match="order"):
        report.validate(data, "qwen")


def test_phase_evidence_detects_mixed_inputs_before_replay():
    smol = report.load("smol")
    qwen = report.load("qwen")
    with pytest.raises(ValueError, match="pass1"):
        report.verify(dict(smol, pass1=qwen["pass1"]))
    with pytest.raises(ValueError, match="configuration"):
        report.validate(dict(smol, machine=dict(smol["machine"], threads=32)), "smol")
    with pytest.raises(ValueError, match="live method order"):
        report.validate(dict(smol, live=smol["live"][::-1]), "smol")
    smol["live"][0]["repairs"] = [42]
    with pytest.raises(ValueError, match="replacement"):
        report.validate(smol, "smol")
    qwen["server"][0]["rows"][0]["exact"] = False
    with pytest.raises(ValueError, match="evidence"):
        report.validate(qwen, "qwen")


def test_live_and_server_wall_bounds():
    data = report.load("smol")
    run = data["live"][0]
    wall = run["wall_s"]
    run["wall_s"] = run["seconds"]
    with pytest.raises(ValueError, match="Impossible duration"):
        report.validate_structure(data, "smol")
    run["wall_s"] = wall
    sample = data["server"][0]
    sample["rows"][0]["elapsed_ms"] = 1001 * sample["seconds"]
    with pytest.raises(ValueError, match="server duration"):
        report.validate_structure(data, "smol")
    for response in sample["rows"]:
        response["elapsed_ms"] = 500 * sample["seconds"]
    with pytest.raises(ValueError, match="server duration"):
        report.validate_structure(data, "smol")


def test_synthetic_response_evidence_round_trip(monkeypatch):
    from benchmarks.llama_cpp import serving

    notes = server.corpus()

    def post(port, key, path, body):
        if path == "/apply-template":
            return "assistant " + server.SYSTEM + " " + body["messages"][1]["content"]
        code = next(r["code"] for r in notes if r["text"] in body["prompt"])
        event = dict(
            content=" " + code + " ",
            stop=True,
            truncated=False,
            stop_type="limit",
            tokens_evaluated=51,
            tokens_predicted=12,
            timings=dict(prompt_n=51, predicted_n=12, cache_n=0),
        )
        return serving.stream(
            [b"data: " + json.dumps(event).encode()], 0, allow_limit=True
        )

    monkeypatch.setattr(server, "post", post)
    rows = server.workload(0, "", notes, list(range(12)))["rows"]
    for row, note in zip(rows, notes, strict=True):
        assert row["exact"] and "answer" not in row
        server.check_answer(row, note["code"], False)
    for change in (
        dict(exact=False),
        dict(answer_sha256="0" * 64),
        dict(generated=10),
        dict(stop_type="unknown"),
    ):
        with pytest.raises(ValueError, match="answer"):
            server.check_answer(dict(rows[0], **change), notes[0]["code"], False)
    with pytest.raises(ValueError, match="Mixed"):
        server.check_answer(rows[0], notes[0]["code"], True)


def test_combined_cost_rounds_only_at_the_end():
    assert "318 measured processes took 1,335.94 seconds" in report.render()
