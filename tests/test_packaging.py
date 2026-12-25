import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import hyponic as hp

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
