"""Capture the operating point outside the clock and a reference within it."""

from subprocess import SubprocessError, check_output
from time import time_ns


def device_state():
    import torch

    props = torch.cuda.get_device_properties(0)
    # Use the visible device even when CUDA_VISIBLE_DEVICES remaps its index.
    identifier = str(props.uuid)
    if not identifier.startswith("GPU-"):
        identifier = "GPU-" + identifier
    state = {"utc_ns": time_ns()}
    try:
        values = (
            check_output(
                [
                    "nvidia-smi",
                    "-i",
                    identifier,
                    "--query-gpu=temperature.gpu,clocks.sm,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            )
            .strip()
            .split(",")
        )
        temp, clock, busy = map(int, values)
    except (OSError, ValueError, SubprocessError) as err:
        state["unavailable"] = type(err).__name__
    else:
        state.update(temperature_c=temp, sm_mhz=clock, busy_pct=busy)
    return state


def observe(op, row, index, total):
    row["position"] = index
    if index % 4 == 0 or index == total:
        row["reference"] = op.baseline()
