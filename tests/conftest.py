import numpy as np
import pytest


@pytest.fixture(autouse=True)
def isolate_numpy_rng():
    # Version 0.1.1 uses NumPy's global generator for every optimizer.
    state = np.random.get_state()
    np.random.seed(0)
    try:
        yield
    finally:
        np.random.set_state(state)
