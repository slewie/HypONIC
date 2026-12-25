import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.integration
@pytest.mark.slow
def test_scope_errors_are_reported_before_deselection(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    tests = tmp_path / "tests"
    tests.mkdir()
    shutil.copyfile(root / "pytest.ini", tmp_path / "pytest.ini")
    shutil.copyfile(root / "tests/conftest.py", tests / "conftest.py")
    (tests / "test_sample.py").write_text(
        """import pytest

@pytest.mark.slow
def test_missing(): pass

@pytest.mark.unit
@pytest.mark.parametrize("x", [
    pytest.param(1, marks=pytest.mark.gpu),
    pytest.param(2, marks=pytest.mark.integration),
])
def test_param(x): pass
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-m", "release"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stderr
    assert "test_missing (found none)" in result.stderr
    assert "test_param[2] (found integration, unit)" in result.stderr
    assert "test_param[1]" not in result.stderr
