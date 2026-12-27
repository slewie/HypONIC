"""Install each archive into its own disposable environment outside the checkout."""

import os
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
for method in (hp.SA, hp.ABC, hp.ACO, hp.GWO, hp.CS):
    solver = method(seed=3, population_size=3, max_evals=7)
    point, score = solver.solve(dict(fit_func=lambda x: x @ x, lb=[-1], ub=[1], minmax="min"))
    assert solver.n_evals == 7 and score == point @ point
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

    def replay(args, *expected):
        output = subprocess.check_output(
            [python, "-I", name, *args], cwd=work, text=True
        )
        print(output, end="", flush=True)
        # Compare whole lines, excluding the repr of the selected parameters.
        actual = tuple(
            line.partition(" | {")[0] if line.startswith("Selected ID ") else line
            for line in output.splitlines()
        )
        if actual != expected:
            raise AssertionError(
                f"Unexpected {name} output for {args!r}: {actual!r}, expected {expected!r}"
            )

    journal = ("--journal", "budget.sqlite")
    replay(
        (*journal, "--pause-after", "7"),
        "Run default | restored 0 | new evaluations 7 | new cache hits 0 | slots left 13",
        "Confirmed 21166 ms | reserved 0 ms",
        "Paused. Repeat the command without --pause-after to continue.",
    )
    replay(
        journal,
        "Run default | restored 7 | new evaluations 13 | new cache hits 0 | slots left 0",
        "Confirmed 63223 ms | reserved 0 ms",
        "SmolLM2 replay | 737 MiB cap | 20/20 slots | 20 evaluations | recorded run cost 63.223 s",
        "Selection only | above cap 5/20 | highest observed peak 809 MiB",
        "Selected ID 9 | 210.512 ms in search",
        "Check | baseline ID 23: 134.625 ms, 767 MiB | ID 9: 196.757 ms, 691 MiB",
        "Selection fits. Baseline exceeds the cap. Payback is undefined.",
    )
    replay(
        ("--memory", "800", "--requests", "20000"),
        "SmolLM2 replay | 800 MiB cap | 20/20 slots | 20 evaluations | recorded run cost 62.797 s",
        "Selection only | above cap 4/20 | highest observed peak 813 MiB",
        "Selected ID 11 | 130.230 ms in search",
        "Check | baseline ID 23: 134.625 ms, 767 MiB | ID 11: 129.981 ms, 767 MiB",
        "Net time saved over 20000 requests: +30.083 s",
        "Break-even: 13523 requests (estimate from one check pair)",
    )


def smoke(archive, work):
    print(
        f"Testing {archive.name} on {sys.platform} {platform.python_version()}",
        flush=True,
    )
    # Match python -m venv. Some POSIX builds locate libpython relative to the executable.
    env = venv.EnvBuilder(with_pip=True, symlinks=os.name != "nt")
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
