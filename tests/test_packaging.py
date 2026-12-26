import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest

import hyponic as hp
from examples import memory_budget
from scripts import smoke_dist

pytestmark = pytest.mark.release


@pytest.mark.slow
def test_readme_examples():
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    examples = re.findall(r"```python\n(.*?)```", readme, re.DOTALL)
    assert examples

    # Keep imports and global state private to each snippet.
    def run(example):
        subprocess.run([sys.executable, "-c", example], check=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, examples))


@pytest.mark.slow
def test_plot_extra(monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gca().get_title()))
    solver = hp.IWPSO(seed=42, epoch=1, population_size=5)
    solver.solve({"fit_func": lambda x: x @ x, "lb": [-1], "ub": [1], "minmax": "min"})
    solver.history.visualize_fitness()
    solver.history.visualize_time()
    assert shown == ["Fitness vs Epochs", "Time vs Epochs"]
    plt.close("all")


def test_walkthrough_rejects_bad_installed_results(tmp_path, monkeypatch, capsys):
    def output(*args):
        monkeypatch.setattr(sys, "argv", ["memory_budget.py", *args])
        memory_budget.main()
        return capsys.readouterr().out

    journal = ("--journal", str(tmp_path / "run.sqlite"))
    reports = [
        output(*journal, "--pause-after", "7"),
        output(*journal),
        output("--memory", "800", "--requests", "20000"),
    ]

    def check(responses):
        with patch.object(subprocess, "check_output", side_effect=responses):
            smoke_dist.check_walkthrough(sys.executable, tmp_path)

    check(reports)
    for index, good, bad in (
        (0, "21166 ms", "0 ms"),
        (1, "63223 ms", "21166 ms"),
        (1, "reserved 0", "reserved 4080"),
        (1, "691 MiB", "738 MiB"),
        (1, "Selection fits.", "The selection failed the independent memory check."),
        (2, "62.797 s", "0.000 s"),
        (2, "+30.083 s", "-30.083 s"),
        (2, "13523 requests", "13522 requests"),
    ):
        changed = reports.copy()
        assert good in changed[index]
        changed[index] = changed[index].replace(good, bad)
        with pytest.raises(AssertionError):
            check(changed)
