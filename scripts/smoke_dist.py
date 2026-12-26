"""Install each archive into its own disposable environment outside the checkout."""

import platform
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = """
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import sys
import hyponic as hp

assert hp.__version__ == version("hyponic")
print("Installed", hp.__version__, "numpy", version("numpy"), "numexpr", version("numexpr"))
assert Path(hp.__file__).is_relative_to(sys.prefix)
for name in ("sklearn", "matplotlib", "optuna", "torch", "triton", "cupy", "threadpoolctl"):
    assert find_spec(name) is None, name
result = hp.minimize(
    lambda p: (p["x"] - 1) ** 2 + (p["y"] - 2) ** 2,
    {"x": range(3), "y": range(3)},
    method="random",
    max_evals=20,
    seed=42,
)
assert result.best_params == {"x": 1, "y": 2}
assert result.n_evals == 9
grid = hp.Study({"size": range(1, 5)}, method="local", unique=True,
                initial=[{"size": 4}], limits=(300,), max_evals=4, seed=7)
result = grid.run(lambda p: hp.Measurement(8 - p["size"], 1, (100 * p["size"],)))
assert grid.trials[0].params == {"size": 4}
assert result.best_params == {"size": 3} and result.n_evals == 4
try:
    hp.minimize(abs, {"x": [1]}, backend="process", max_evals=1)
except ImportError as exc:
    assert "hyponic[parallel]" in str(exc)
else:
    raise AssertionError("Expected missing process dependency")
solver = hp.IWPSO(seed=1, max_evals=5)
solver.solve(dict(fit_func=lambda x: x @ x, lb=[-1], ub=[1], minmax="min"))
try:
    solver.history.visualize_time()
except ImportError as exc:
    assert "hyponic[plot]" in str(exc)
else:
    raise AssertionError("Expected missing plot dependency")
"""
PLOT = """
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hyponic as hp

solver = hp.IWPSO(seed=1, population_size=4, epoch=2)
solver.solve(dict(fit_func=lambda x: x @ x, lb=[-1], ub=[1], minmax="min"))
with patch.object(plt, "show", side_effect=lambda: plt.gcf().canvas.draw()) as show:
    solver.history.visualize_fitness()
    solver.history.visualize_time()
    assert show.call_count == len(plt.get_fignums()) == 2
plt.close("all")
"""


def check_walkthrough(python, work):
    name = "memory_budget.py"
    shutil.copyfile(ROOT / "examples" / name, work / name)

    def replay(*args):
        output = subprocess.check_output(
            [python, "-I", name, *args], cwd=work, text=True
        )
        print(output, end="", flush=True)
        return output

    journal = ("--journal", "budget.sqlite")
    paused = replay(*journal, "--pause-after", "7")
    assert "slots left 13" in paused
    resumed = replay(*journal)
    assert "restored 7 | new evaluations 13" in resumed
    assert "Selected ID 9 " in resumed and "Baseline exceeds the cap" in resumed
    relaxed = replay("--memory", "800", "--requests", "20000")
    assert "Selected ID 11 " in relaxed and "Break-even: 13523 requests" in relaxed


def smoke(archive, work):
    print(
        f"Testing {archive.name} on {sys.platform} {platform.python_version()}",
        flush=True,
    )
    env = venv.EnvBuilder(with_pip=True)
    env.create(work)
    python = env.ensure_directories(work).env_exe

    def run(*args):
        subprocess.run([python, "-I", *args], cwd=work, check=True)

    def example(name):
        shutil.copyfile(ROOT / "examples" / name, work / name)
        run(name)

    def install(extra=None):
        target = f"hyponic[{extra}] @ {archive.as_uri()}" if extra else str(archive)
        run("-m", "pip", "install", "-q", target)
        run("-m", "pip", "check")

    install()
    run("-c", CHECK)
    example("function_optimizing.py")
    example("source_replay.py")
    check_walkthrough(python, work)
    install("parallel")
    example("parallel_search.py")
    install("sklearn")
    example("automatic_hyperparameters.py")
    install("plot")
    run("-c", PLOT)
    run("-m", "pip", "list", "--format=freeze")


if __name__ == "__main__":
    dist = ROOT / "dist"
    for pattern in ("*.whl", "*.tar.gz"):
        (archive,) = dist.glob(pattern)
        with tempfile.TemporaryDirectory() as workdir:
            smoke(archive, Path(workdir))
