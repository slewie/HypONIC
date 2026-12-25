"""Install each archive into its own disposable environment outside the checkout."""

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
assert Path(hp.__file__).is_relative_to(sys.prefix)
for name in ("sklearn", "matplotlib", "optuna", "torch", "cupy", "threadpoolctl"):
    assert find_spec(name) is None, name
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


def smoke(archive, work):
    print(f"Testing {archive.name} on {sys.platform}", flush=True)
    env = venv.EnvBuilder(with_pip=True)
    env.create(work)
    python = env.ensure_directories(work).env_exe

    def run(*args):
        subprocess.run([python, "-I", *args], cwd=work, check=True)

    def example(name):
        shutil.copyfile(ROOT / "examples" / name, work / name)
        run(name)

    run("-m", "pip", "install", "-q", str(archive))
    run("-c", CHECK)
    example("function_optimizing.py")
    example("source_replay.py")
    run("-m", "pip", "install", "-q", f"hyponic[parallel] @ {archive.as_uri()}")
    run("-m", "pip", "check")
    example("parallel_search.py")
    run("-m", "pip", "install", "-q", f"hyponic[sklearn] @ {archive.as_uri()}")
    run("-m", "pip", "check")
    example("automatic_hyperparameters.py")


if __name__ == "__main__":
    dist = ROOT / "dist"
    for pattern in ("*.whl", "*.tar.gz"):
        (archive,) = dist.glob(pattern)
        with tempfile.TemporaryDirectory() as workdir:
            smoke(archive, Path(workdir))
