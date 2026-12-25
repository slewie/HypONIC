import hashlib

import pytest

from scripts.check_dist import verify_release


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
