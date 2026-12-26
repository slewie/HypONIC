import pytest

from benchmarks.llama_cpp import plot, report
from examples import llama_bench


@pytest.mark.unit
def test_offline_demo(capsys):
    llama_bench.main()
    output = capsys.readouterr().out
    assert "Synthetic PP256: 12,800 tokens/s" in output
    assert "Synthetic TG64: 320 tokens/s" in output


@pytest.mark.unit
def test_plot_waits_for_all_runs_and_stops_at_horizon():
    first = [
        dict(elapsed_s=2, status="ok", tg=320),
        dict(elapsed_s=5, status="ok", tg=450),
    ]
    other = [
        dict(elapsed_s=1, status="pp_floor", tg=400),
        dict(elapsed_s=3, status="ok", tg=300),
    ]
    assert plot.trajectory([first, other], 4) == [(3, 310), (4, 310)]


@pytest.mark.integration
def test_plot_from_saved_observations(tmp_path):
    root = report.ROOT
    short = report.read_csv(root / "short.csv")
    svg = tmp_path / "test.svg"
    plot.draw(short, svg)
    text = svg.read_text(encoding="utf-8")
    assert "Optuna TPE" in text and "Confirmed TG" in text
