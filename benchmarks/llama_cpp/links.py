"""Local Markdown links for reports written outside the reference directory."""

import os
from pathlib import Path
from urllib.parse import quote


def link(directory, label, target, fragment=""):
    """Keep the label if the target is missing or on a different drive."""
    if not target.is_file():
        return label
    try:
        relative = os.path.relpath(target.resolve(), directory.resolve())
    except ValueError:
        return label
    url = quote(Path(relative).as_posix())
    if fragment:
        url += "#" + quote(fragment)
    return f"[{label}]({url})"
