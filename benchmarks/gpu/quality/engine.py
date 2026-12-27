"""Run one full IWPSO search. Keep profiling and correctness probes off its clock."""

import tracemalloc
from time import perf_counter_ns

import numpy as np

from ..population import motion, optimize, records, sphere
from ..profile import Stages
from . import protocol as p
from . import workload as w


def now():
    return perf_counter_ns()


def ms(start):
    return (now() - start) / 1e6


def host(value):
    return np.array(
        value
        if isinstance(value, (np.ndarray, np.generic))
        else value.detach().cpu().numpy(),
        copy=True,
    )


class Engine:
    def __init__(self, method):
        self.method = method
        if method == "numpy":
            self.xp = np
        else:
            import torch

            self.xp = torch
        self.ops = None
        self.compile_ms = []

    def operators(self):
        if self.ops is not None:
            return self.ops
        ops = (motion, records, w.loss)
        if self.method == "compiled":
            torch = self.xp
            inductor = torch._dynamo.lookup_backend("inductor")

            def backend(gm, inputs):
                start = now()
                result = inductor(gm, inputs)
                self.compile_ms.append(ms(start))
                return result

            ops = tuple(
                torch.compile(op, fullgraph=True, dynamic=False, backend=backend)
                for op in ops
            )
        self.ops = ops
        return ops

    def run(
        self,
        data,
        seed,
        *,
        trace=None,
        mark=None,
        tape=None,
        capture=None,
        control=False,
        annotate=False,
    ):
        xp = self.xp
        move, update, score = self.operators()
        centered, delta, base = w.inputs(data)
        if xp is np:
            work = np.empty((w.POP, len(delta)))

            def objective(x):
                return w.cpu_loss(x, centered, delta, base, work)
        else:
            centered = xp.as_tensor(centered, device="cuda")
            delta = xp.as_tensor(delta, device="cuda")
            # A Python int specializes both the full and tail graphs by value.
            base = xp.as_tensor(base, dtype=xp.float64, device="cuda")

            def objective(x):
                return score(x, centered, delta, base, xp)

        if control:
            objective = sphere
        if mark:
            mark("inputs")

        def observe(used, state):
            if trace is not None and used != w.BUDGET and used % w.STEP == 0:
                position = host(state.g_best_coords)
                value = state.g_best.item()
                trace.append((used, value, position, now()))
            if capture is not None:
                capture[-1].update(
                    {name: host(x) for name, x in state._asdict().items()}
                )

        if capture is not None:
            original = objective

            def measured(x):
                values = original(x)
                capture.append(dict(values=host(values)))
                return values

            objective = measured

        if annotate:

            def wrap(label, func):
                def wrapped(*args):
                    with xp.profiler.record_function("iwpso." + label):
                        return func(*args)

                return wrapped

            move = wrap("motion", move)
            update = wrap("records", update)
            objective = wrap("objective", objective)
        return optimize(
            (w.POP, w.DIM),
            w.BUDGET,
            seed,
            objective,
            xp=xp,
            tape=tape,
            move=move,
            update=update,
            mark=mark,
            observe=observe if capture is not None or trace is not None else None,
        )

    def sync(self):
        if self.xp is not np:
            self.xp.cuda.synchronize()

    def measure(self, data, seed, mode):
        if mode not in ("plain", "trace", "events"):
            raise ValueError("Invalid pass")
        cuda = self.xp is not np
        trace = [] if mode == "trace" else None
        stage = Stages(self.xp) if mode == "events" else None
        self.sync()
        if cuda:
            self.xp.cuda.reset_peak_memory_stats()
        count = len(self.compile_ms)
        start = now()
        if stage:
            stage.mark("start")
        result = self.run(data, seed, trace=trace, mark=stage.mark if stage else None)
        self.sync()
        end = now()
        elapsed = (end - start) / 1e6
        if (
            result.failures
            or result.evaluations != w.BUDGET
            or w.check(result.position, data)["loss"] != result.score
        ):
            raise ValueError("Invalid search result")
        output = dict(
            ms=elapsed,
            loss=int(result.score),
            position=result.position.tolist(),
            compiler_ms=self.compile_ms[count:],
        )
        if cuda:
            output["peak"] = self.xp.cuda.max_memory_allocated()
            if output["peak"] > p.MEMORY:
                raise MemoryError("Tensor limit exceeded")
        if stage:
            output["intervals"] = stage.totals()
        if trace is not None:
            trace.append((w.BUDGET, result.score, result.position, end))
            if tuple(t[0] for t in trace) != p.CHECKS:
                raise ValueError("Wrong checkpoint schedule")
            output["trace"] = []
            for used, value, position, stamp in trace:
                if w.check(position, data)["loss"] != value:
                    raise ValueError("Invalid checkpoint")
                output["trace"].append([used, int(value), (stamp - start) / 1e6])
            output["first"] = next(
                (
                    r[2].tolist()
                    for r in trace
                    if r[1]
                    <= p.TARGET["arc" if len(data[1]) == w.SIZES["arc"] else "pool"]
                ),
                None,
            )
        return output

    def memory(self, data, seed):
        tracemalloc.start()
        try:
            self.run(data, seed)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        if peak > p.MEMORY:
            raise MemoryError("Array limit exceeded")
        return peak


def verify_replay(result, expected):
    if (
        result.score != expected["loss"]
        or result.failures
        or result.evaluations != w.BUDGET
        or not np.array_equal(result.position, expected["position"])
    ):
        raise ValueError("Profiler changed the search result")


def activity(engine, data, seed, expected):
    """Sum actual CUDA activities once. CPU scopes provide diagnostic attribution."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        result = engine.run(data, seed, annotate=True)
        engine.sync()
    verify_replay(result, expected)
    events = prof.events()
    # Kineto also emits GPU-side spans for record_function. These enclose
    # kernels and launch gaps and must never count as device activities.
    cuda = [
        e for e in events if e.device_type.name == "CUDA" and not e.is_user_annotation
    ]
    if not cuda:
        raise RuntimeError("Missing CUDA activity")
    by_scope = {}
    for event in events:
        if event.device_type.name != "CPU" or not event.kernels:
            continue
        owner = event
        while owner is not None and not owner.name.startswith("iwpso."):
            owner = owner.cpu_parent
        label = owner.name.split(".")[1] if owner is not None else "other"
        by_scope[label] = (
            by_scope.get(label, 0.0) + sum(k.duration for k in event.kernels) / 1000
        )
    total = sum(e.time_range.elapsed_us() for e in cuda) / 1000
    transfers = {
        key: sum(
            e.time_range.elapsed_us()
            for e in cuda
            if e.name.startswith("Memcpy " + key)
        )
        / 1000
        for key in ("HtoD", "DtoH")
    }
    return dict(events=len(cuda), ms=total, scopes=by_scope, transfers=transfers)
