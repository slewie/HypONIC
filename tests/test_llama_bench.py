from pathlib import Path

import pytest

from benchmarks.llama_cpp import protocol, runner

pytestmark = pytest.mark.unit
SAMPLE = Path(runner.__file__).with_name("sample.jsonl").read_text(encoding="utf-8")


def test_separate_prompt_and_generation():
    result = runner.parse(SAMPLE)
    assert (result["pp"], result["tg"]) == (12800, 320)
    assert result["tg_range"] == [250, 400]
    assert result["steady_s"] == pytest.approx(0.6776)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{}",
        SAMPLE * 2,
        "null\nnull",
        SAMPLE.replace("16000,", "16,"),
        SAMPLE.replace("256,", "512,"),
        SAMPLE.replace("320,", ""),
        SAMPLE.replace("200000000", "0"),
    ],
)
def test_bad_workload_or_units(text):
    with pytest.raises(ValueError):
        runner.parse(text)


def test_build_without_jsonl_or_required_flags(monkeypatch, tmp_path):
    model = tmp_path / "model.gguf"
    model.touch()
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *a, **k: runner.subprocess.CompletedProcess([], 0, b"csv", b""),
    )
    with pytest.raises(ValueError, match="JSONL"):
        runner.probe(tmp_path)
    with pytest.raises(ValueError, match="--offline"):
        runner.command(tmp_path, model, set())


def test_grid_has_no_inactive_choices_or_aliases():
    cuda = protocol.grid()
    assert len(set(cuda)) == len(cuda) == 96
    cpu = protocol.grid("none")
    assert len(set(cpu)) == len(cpu) == 24
    assert all(not c.layers and "--flash-attn" not in c.options() for c in cpu)
    with pytest.raises(ValueError):
        protocol.grid("other")


@pytest.mark.parametrize(
    "values",
    [
        (8, 64, 128),
        (8, 512, 512),
        (8, 128, 64, 26, "on"),
        (4, 64, 64, 0, "off"),
        (4, 64, 64, 25, "auto"),
    ],
)
def test_invalid_setting(values):
    with pytest.raises(ValueError):
        protocol.Setting(*values)


def test_constraints_require_known_memory():
    check = protocol.feasibility
    assert check(10000, 2048, 3072) == "ok"
    assert check(9999, 2048, 3072) == "pp_floor"
    assert check(11000, 2049, 100) == "ram_limit"
    assert check(11000, 100, 3073) == "vram_limit"
    assert check(11000, 100, None) == "unknown_memory"
    assert check(11000, float("nan"), 200) == "unknown_memory"
    assert check(11000, 100, None, gpu=False) == "ok"


def test_reject_silently_normalized_batch():
    import json

    row = dict(
        build_commit="7b923e60a",
        devices="CUDA0",
        type_k="f16",
        type_v="f16",
        n_batch=2048,
        n_ubatch=512,
        n_gpu_layers=-1,
        flash_attn=-1,
    )
    raw = "\n".join([json.dumps(row)] * 2)
    log = "offloaded 25/25 layers to GPU\n" + "".join(
        f"llama_context: n_ctx = 256\nllama_context: n_batch = {n}\nllama_context: n_ubatch = {n}\nresolve_fused_ops: Flash Attention enabled\n"
        for n in [256, 64]
    )
    protocol.verify(raw, log, runner.SHORT, None)
    with pytest.raises(ValueError, match="effective n_batch"):
        protocol.verify(
            raw, log.replace("n_batch = 256", "n_batch = 128"), runner.SHORT, None
        )
