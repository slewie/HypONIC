from pathlib import Path

import numpy as np
import pytest

TESTS_DIR = Path(__file__).parent
SCOPES = {"unit", "integration", "release"}


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    """Validate all project cases before pytest applies -m and -k filters."""
    errors = []
    for item in items:
        if not item.path.is_relative_to(TESTS_DIR):
            continue
        scopes = SCOPES.intersection(mark.name for mark in item.iter_markers())
        if len(scopes) != 1:
            found = ", ".join(sorted(scopes)) or "none"
            errors.append(f"{item.nodeid} (found {found})")
    if errors:
        raise pytest.UsageError(
            "Expected exactly one scope marker (unit, integration or release) per test.\n"
            + "\n".join(errors)
        )


@pytest.fixture(autouse=True)
def isolate_numpy_rng():
    # Version 0.1.1 uses NumPy's global generator for every optimizer.
    state = np.random.get_state()
    np.random.seed(0)
    try:
        yield
    finally:
        np.random.set_state(state)
