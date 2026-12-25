from pathlib import Path

import pytest

from benchmarks.llama_cpp import runner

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
