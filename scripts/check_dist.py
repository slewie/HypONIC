"""Check both distribution manifests against tracked package sources."""

import subprocess
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path


def check_files(actual, expected):
    actual = list(actual)
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(
            f"Unexpected or missing archive members: {set(actual) ^ expected}"
        )


def main():
    (wheel,) = Path("dist").glob("*.whl")
    (source,) = Path("dist").glob("*.tar.gz")
    tracked = subprocess.check_output(
        ["git", "ls-files", "hyponic/*.py"], text=True
    ).splitlines()
    package = set(tracked)
    if "hyponic/__init__.py" not in package:
        raise ValueError("Run from the root of a Git checkout")
    stem = source.name.removesuffix(".tar.gz")
    info = f"{stem}.dist-info"
    with zipfile.ZipFile(wheel) as archive:
        check_files(
            archive.namelist(),
            package
            | {
                f"{info}/{name}"
                for name in (
                    "licenses/LICENSE",
                    "METADATA",
                    "RECORD",
                    "WHEEL",
                    "top_level.txt",
                )
            },
        )
        metadata = BytesParser().parsebytes(archive.read(f"{info}/METADATA"))

    files = package | {
        "LICENSE",
        "CHANGELOG.md",
        "MANIFEST.in",
        "README.md",
        "PKG-INFO",
        "pyproject.toml",
        "setup.cfg",
    }
    files.update(
        f"hyponic.egg-info/{name}"
        for name in (
            "PKG-INFO",
            "SOURCES.txt",
            "dependency_links.txt",
            "requires.txt",
            "top_level.txt",
        )
    )
    with tarfile.open(source) as archive:
        check_files(
            (m.name for m in archive if not m.isdir()), {f"{stem}/{p}" for p in files}
        )
        source_metadata = BytesParser().parsebytes(
            archive.extractfile(f"{stem}/PKG-INFO").read()
        )
    for name in (
        "Name",
        "Version",
        "Requires-Python",
        "Requires-Dist",
        "Provides-Extra",
    ):
        if not metadata[name] or source_metadata.get_all(name) != metadata.get_all(
            name
        ):
            raise ValueError(f"Inconsistent metadata: {name}")
    if metadata["Name"] != "hyponic" or stem != f"hyponic-{metadata['Version']}":
        raise ValueError("Invalid project name or version")
    print(
        f"{stem}: both manifests match {len(package)} tracked modules and expected metadata"
    )


if __name__ == "__main__":
    main()
