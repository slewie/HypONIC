"""Write a public run manifest without local paths, GPU IDs or hostnames."""

import argparse
import os
import platform
from importlib.metadata import distributions
from pathlib import Path
from subprocess import check_output

import torch
import triton

from .provenance import begin


def manifest():
    ptxas = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "ptxas"
    gpu = torch.cuda.get_device_properties(0)
    return dict(
        python=platform.python_version(),
        system=platform.system(),
        machine=platform.machine(),
        processor=next(
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        gcc=check_output(["gcc", "-dumpfullversion"], text=True).strip(),
        cuda=torch.version.cuda,
        torch=torch.__version__,
        triton=triton.__version__,
        ptxas=check_output([str(ptxas), "--version"], text=True).splitlines()[-2],
        gpu=gpu.name,
        capability=[gpu.major, gpu.minor],
        memory=gpu.total_memory,
        driver=check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
                "-i",
                "0",
            ],
            text=True,
        ).strip(),
        shared_memory=triton.runtime.driver.active.utils.get_device_properties(0)[
            "max_shared_mem"
        ],
        settings={
            k: os.environ.get(k)
            for k in (
                "TRITON_DEFAULT_FP_FUSION",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "TORCHINDUCTOR_COMPILE_THREADS",
            )
        },
        packages=dict(sorted((p.metadata["Name"], p.version) for p in distributions())),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    begin(args.directory, manifest(), repeat=args.repeat)
