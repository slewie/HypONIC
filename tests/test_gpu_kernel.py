import pytest

from benchmarks.gpu.protocol import SAMPLES, SHARED_BYTES, grid

pytestmark = pytest.mark.integration


def test_protocol_grid():
    for scale, counts in [("small", (16, 16)), ("large", (72, 70))]:
        tiles = grid(scale)
        assert (
            len(set(tiles)),
            sum(t.shared_bytes <= SHARED_BYTES for t in tiles),
        ) == counts


@pytest.mark.gpu
def test_gemm_boundaries_and_correctness_gate():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("triton")
    from benchmarks.gpu.kernel import Product, inputs, isolated_kernel

    with isolated_kernel() as kernel:
        a, b = inputs((35, 17, 33), 1)
        for x, y in [
            (a, b),
            (a.T.contiguous().T, b.T.contiguous().T),
            (a * 0, b),
            (a.sign(), b.sign()),
        ]:
            op = Product(x, y)
            result = op.evaluate(kernel, grid("small")[0])
            assert result["error"] is None, result
            assert len(result["device_us"]) == len(result["host_us"]) == SAMPLES
        assert op.baseline()["us"] > 0
        assert op.measure(lambda: None)["error"] == "incorrect_output"
        assert op.measure(lambda: op.out.zero_())["us"] is None
        for bad in (float("nan"), float("inf"), -float("inf")):
            with pytest.raises(ValueError):
                Product(a * bad, b)
        with pytest.raises(ValueError):
            Product(a.expand(2, *a.shape), b)
        with pytest.raises(ValueError):
            op.evaluate(kernel, grid("large")[-1])

        def oom():
            raise torch.cuda.OutOfMemoryError()

        assert op.measure(oom)["error"] == "oom"

        def broken():
            raise RuntimeError("build failed")

        assert "build failed" in op.measure(broken)["error"]
        # The disk and process caches must both be private to cold searches.
        tile = grid("small")[0]
        assert op.evaluate(kernel, tile)["builds"] == 0
    with isolated_kernel() as fresh:
        result = op.evaluate(fresh, tile)
        assert result["builds"] == 1 and result["disk_hits"] == 0


@pytest.mark.gpu
def test_replay_must_overwrite_the_entire_output(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("triton")
    from benchmarks.gpu.kernel import Product, inputs

    op = Product(*inputs((35, 17, 33), 42))

    def wrong_capture():
        if torch.cuda.is_current_stream_capturing():
            op.out.zero_()
        else:
            op.out.copy_(op.reference)

    def partial_capture():
        if torch.cuda.is_current_stream_capturing():
            op.out[:-1].copy_(op.reference[:-1])
        else:
            op.out.copy_(op.reference)

    for fn in (wrong_capture, partial_capture):
        result = op.measure(fn)
        assert result["error"] == "incorrect_replay" and result["us"] is None
        assert "device_us" not in result

    replay = torch.cuda.CUDAGraph.replay
    count = 0

    def corrupt_last(graph):
        nonlocal count
        count += 1
        replay(graph)
        if count == SAMPLES + 1:
            op.out.zero_()

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", corrupt_last)
    result = op.baseline()
    assert count == SAMPLES + 1
    assert result["error"] == "incorrect_replay" and result["us"] is None
    assert "device_us" not in result


@pytest.mark.gpu
@pytest.mark.parametrize("initial", [True, False])
def test_restore_precision_after_reference_and_capture(monkeypatch, initial):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("triton")
    from benchmarks.gpu.kernel import Product, inputs

    matmul = torch.backends.cuda.matmul

    def settings():
        return (
            matmul.allow_fp16_reduced_precision_reduction,
            getattr(matmul, "allow_fp16_reduced_precision_reduction_split_k", None),
        )

    original = settings()
    split = original[1] is not None
    a, b = inputs((35, 17, 33), 1)
    mm = torch.mm
    calls = []

    def checked(*args, **kwargs):
        calls.append(torch.cuda.is_current_stream_capturing())
        assert settings() == (False, True if split else None)
        return mm(*args, **kwargs)

    def fail(*args, **kwargs):
        assert not settings()[0]
        raise RuntimeError("reference failed")

    try:
        matmul.allow_fp16_reduced_precision_reduction = (
            (initial, initial) if split else initial
        )
        before = settings()
        monkeypatch.setattr(torch, "mm", checked)
        op = Product(a, b)
        assert calls == [False] and settings() == before
        result = op.baseline()
        assert result["error"] is None and any(calls)
        assert settings() == before

        monkeypatch.setattr(torch, "mm", fail)
        with pytest.raises(RuntimeError, match="reference failed"):
            Product(a, b)
        assert settings() == before
        assert "reference failed" in op.baseline()["error"]
        assert settings() == before

        monkeypatch.setattr(op, "measure", fail)
        with pytest.raises(RuntimeError, match="reference failed"):
            op.baseline()
        assert settings() == before
    finally:
        matmul.allow_fp16_reduced_precision_reduction = (
            original if split else original[0]
        )
