"""Triton GEMM and a correctness-gated timer. Requires the GPU environment."""

from contextlib import contextmanager
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import triton
import triton.language as tl

from .protocol import MEMORY_LIMIT, REPLAYS, SAMPLES, SHARED_BYTES, WARMUP


def _matmul(
    A,
    B,
    C,
    M,
    N,
    K,
    am,
    ak,
    bk,
    bn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for i in range(tl.cdiv(K, BK)):
        ks = i * BK + tl.arange(0, BK)
        a = tl.load(
            A + rows[:, None] * am + ks[None, :] * ak,
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            B + ks[:, None] * bk + cols[None, :] * bn,
            (ks[:, None] < K) & (cols[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
    tl.store(
        C + rows[:, None] * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


def config(tile):
    return triton.Config(
        dict(BM=tile.BM, BN=tile.BN, BK=tile.BK),
        num_warps=tile.num_warps,
        num_stages=tile.num_stages,
    )


@contextmanager
def isolated_kernel():
    """Private disk cache and fresh in-memory specialization table per search."""
    from triton.runtime import driver

    if driver.active.utils.get_device_properties(0)["max_shared_mem"] < SHARED_BYTES:
        raise RuntimeError("Device below the protocol shared memory limit")
    with TemporaryDirectory() as folder, triton.knobs.cache.scope():
        triton.knobs.cache.dir = folder
        yield triton.jit(_matmul)


def inputs(shape, seed):
    m, n, k = shape
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def draw(r, c):
        return torch.empty(r, c, device="cuda", dtype=torch.float16).uniform_(
            -1, 1, generator=gen
        )

    return draw(m, k), draw(k, n)


def _samples(call, out, valid):
    for _ in range(WARMUP):
        call()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        graph.capture_begin()
        try:
            for _ in range(REPLAYS):
                call()
        finally:
            graph.capture_end()
    # A correct eager launch must not mask missing stores in the captured graph.
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    if not valid():
        return {"error": "incorrect_replay"}
    start, stop = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    device, host = [], []
    for index in range(SAMPLES):
        if index == SAMPLES - 1:
            out.fill_(float("nan"))
            torch.cuda.synchronize()
        t = perf_counter()
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        host.append(round((perf_counter() - t) * 1e6 / REPLAYS, 4))
        device.append(round(start.elapsed_time(stop) * 1000 / REPLAYS, 4))
    if not valid():
        return {"error": "incorrect_replay"}
    if min(device) <= 0:
        raise RuntimeError("Invalid elapsed time")
    return dict(us=median(device), device_us=device, host_us=host)


@contextmanager
def _fp32_reductions():
    """Scope the process-wide cuBLAS setting to reference and baseline calls."""
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_fp16_reduced_precision_reduction
    # In the pinned PyTorch, setting a bool also enables split-K.
    split_k = getattr(matmul, "allow_fp16_reduced_precision_reduction_split_k", None)
    if split_k is not None:
        previous = (previous, split_k)
    try:
        matmul.allow_fp16_reduced_precision_reduction = False
        yield
    finally:
        matmul.allow_fp16_reduced_precision_reduction = previous


class Product:
    """Own contiguous output and reference, with positive-stride FP16 operands."""

    def __init__(self, a, b):
        if (
            a.ndim != 2
            or b.ndim != 2
            or a.shape[1] != b.shape[0]
            or a.device != b.device
            or a.device != torch.device("cuda", torch.cuda.current_device())
            or any(
                t.dtype != torch.float16
                or t.numel() == 0
                or min(t.stride()) <= 0
                or not torch.isfinite(t).all()
                for t in (a, b)
            )
        ):
            raise ValueError("Expected finite, compatible FP16 CUDA matrices")
        self.a, self.b = a, b
        self.m, self.k = a.shape
        self.n = b.shape[1]
        with _fp32_reductions():
            self.reference = torch.mm(a, b)
        self.out = torch.empty_like(self.reference)
        torch.cuda.synchronize()

    def grid(self, meta):
        return (triton.cdiv(self.m, meta["BM"]), triton.cdiv(self.n, meta["BN"]))

    def launch(self, kernel, **params):
        kernel[self.grid](
            self.a,
            self.b,
            self.out,
            self.m,
            self.n,
            self.k,
            *self.a.stride(),
            *self.b.stride(),
            **params,
        )

    def evaluate(self, kernel, tile):
        if tile.shared_bytes > SHARED_BYTES:
            raise ValueError("Tile exceeds the shared memory budget")
        params = config(tile).all_kwargs()
        return self.measure(lambda: self.launch(kernel, **params))

    def baseline(self):
        with _fp32_reductions():
            return self.measure(lambda: torch.mm(self.a, self.b, out=self.out))

    def _valid(self):
        return bool(torch.isfinite(self.out).all()) and torch.allclose(
            self.out, self.reference, atol=0.02, rtol=0.01
        )

    def measure(self, call):
        builds = []

        def record(*, cache_hit, **kwargs):
            builds.append(cache_hit)

        result = {"us": None, "error": None}
        self.out.fill_(float("nan"))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        phase = "first_launch"
        with triton.knobs.compilation.scope():
            triton.knobs.compilation.listener = record
            try:
                call()
                torch.cuda.synchronize()
                result["first_ms"] = round((perf_counter() - start) * 1000, 4)
                phase = "validation"
                if not self._valid():
                    result["error"] = "incorrect_output"
                else:
                    phase = "timing"
                    result.update(_samples(call, self.out, self._valid))
            except torch.cuda.OutOfMemoryError:
                result["error"] = "oom"
            except (triton.TritonError, RuntimeError) as exc:
                result["error"] = (
                    phase
                    + ":"
                    + type(exc).__name__
                    + ":"
                    + str(exc).partition("\n")[0][:160]
                )
        peak = torch.cuda.max_memory_allocated()
        if peak > MEMORY_LIMIT:
            raise MemoryError("Tensor allocation limit exceeded")
        result.update(
            builds=builds.count(False), disk_hits=builds.count(True), peak_bytes=peak
        )
        return result
