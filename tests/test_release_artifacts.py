import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.check_dist import verify_release

pytestmark = pytest.mark.release

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def release(tmp_path):
    wheel = tmp_path / "hyponic-0.2.0-py3-none-any.whl"
    source = tmp_path / "hyponic-0.2.0.tar.gz"
    wheel.write_bytes(b"wheel")
    source.write_bytes(b"source")
    hashes = [hashlib.sha256(data).hexdigest() for data in (b"wheel", b"source")]
    return (wheel, source), hashes


def test_release_hashes_are_bound_to_the_correct_files(tmp_path, release):
    _, hashes = release
    verify_release(tmp_path, "0.2.0", *hashes)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_release(tmp_path, "0.2.0", *reversed(hashes))


@pytest.mark.parametrize("index", [0, 1])
def test_changed_release_file(tmp_path, release, index):
    paths, hashes = release
    paths[index].write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_release(tmp_path, "0.2.0", *hashes)


def test_release_requires_exactly_the_expected_files(tmp_path, release):
    (_, source), hashes = release
    with pytest.raises(ValueError, match="missing"):
        verify_release(tmp_path, "0.2.1", *hashes)
    source.unlink()
    with pytest.raises(ValueError, match="missing"):
        verify_release(tmp_path, "0.2.0", *hashes)
    source.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        verify_release(tmp_path, "0.2.0", *hashes)


def test_release_rejects_stale_files(tmp_path, release):
    _, hashes = release
    (tmp_path / "stale.whl").touch()
    with pytest.raises(ValueError, match="stale.whl"):
        verify_release(tmp_path, "0.2.0", *hashes)


@pytest.fixture(scope="module")
def built_releases(tmp_path_factory):
    """Build real archives offline, changing one input at a time."""
    root = tmp_path_factory.mktemp("archives")
    for variant in ("current", "old_docs", "old_module"):
        tree = root / variant
        (tree / "hyponic").mkdir(parents=True)
        for name in ("pyproject.toml", "MANIFEST.in", "LICENSE"):
            shutil.copyfile(ROOT / name, tree / name)
        (tree / "hyponic/__init__.py").write_bytes(b'__version__ = "0.2.0"\r\n')
        (tree / "hyponic/core.py").write_bytes(
            b"value = 0\r\n" if variant == "old_module" else b"value = 1\r\n"
        )
        (tree / "README.md").write_text(
            "Old" if variant == "old_docs" else "Café\n\nExample", encoding="utf-8"
        )
        (tree / "CHANGELOG.md").write_bytes(b"Changes\r\n")
        subprocess.run(
            [sys.executable, "-m", "build", "--no-isolation"], cwd=tree, check=True
        )
    return root


def git_env():
    # Keep Git operations local to the fixture even when invoked by a Git hook.
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


@pytest.fixture(scope="module")
def committed_sources(tmp_path_factory, built_releases):
    """Prepare HEAD and the divergent index once for all archive combinations."""
    repo = tmp_path_factory.mktemp("checkout")

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, env=git_env(), check=True)

    current = built_releases / "current"
    for name in (
        "hyponic/__init__.py",
        "hyponic/core.py",
        "README.md",
        "CHANGELOG.md",
        "MANIFEST.in",
        "LICENSE",
        "pyproject.toml",
    ):
        path = repo / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes((current / name).read_bytes().replace(b"\r\n", b"\n"))

    git("init", "-q")
    git("config", "core.autocrlf", "false")
    git("add", ".")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "commit",
        "-qm",
        "Fixture",
        "--no-gpg-sign",
    )
    (repo / "README.md").write_bytes(b"Old")
    git("add", "README.md")

    return repo


@pytest.mark.slow
@pytest.mark.parametrize(
    "wheel,source,problem",
    [
        ("current", "current", None),
        ("old_docs", "old_docs", "README.md"),
        ("old_docs", "current", "wheel description"),
        ("current", "old_docs", "sdist/README.md"),
        ("old_module", "current", "wheel/hyponic/core.py"),
        ("current", "old_module", "sdist/hyponic/core.py"),
    ],
)
def test_release_cli_checks_committed_sources(
    tmp_path, built_releases, committed_sources, wheel, source, problem
):
    repo = shutil.copytree(committed_sources, tmp_path / "repo")
    dist = repo / "dist"
    dist.mkdir()
    hashes = []
    for variant, pattern in [(wheel, "*.whl"), (source, "*.tar.gz")]:
        (archive,) = (built_releases / variant / "dist").glob(pattern)
        shutil.copyfile(archive, dist / archive.name)
        hashes.append(hashlib.sha256(archive.read_bytes()).hexdigest())

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/check_dist.py"),
            "--verify-release",
            "0.2.0",
            *hashes,
        ],
        cwd=repo,
        env=git_env(),
        check=False,  # Negative cases assert the CLI error below.
        capture_output=True,
        text=True,
    )
    if problem is None:
        assert result.returncode == 0, result.stderr
        assert "Git commit" in result.stdout
    else:
        assert result.returncode != 0
        assert "Content differs from Git commit:" in result.stderr
        assert problem in result.stderr
