import json
from pathlib import Path
from statistics import median
from xml.etree import ElementTree

import numpy as np
import pytest

from benchmarks.gpu.quality import analysis, report, results
from benchmarks.gpu.quality import evidence as e
from benchmarks.gpu.quality import protocol as p
from benchmarks.gpu.quality import workload as w
from benchmarks.gpu.quality.diagnostics import parity
from benchmarks.gpu.quality.engine import Engine

pytestmark = pytest.mark.integration


def test_pilot_targets_and_disjoint_seeds():
    reference = json.loads(
        Path(w.__file__).with_name("data").joinpath("pilot.json").read_text()
    )
    seen = set(w.PILOT)
    for name in w.SIZES:
        row = reference[name]
        assert row["inputs"] == p.VALIDATION[name]
        assert (
            int(median(x[11] for x in row["paths"]))
            == p.TARGET[name]
            < min(row["single"])
        )
        assert min(row["times"], key=lambda k: median(row["times"][k])) == str(
            p.THREADS[name]
        )
        for session in p.SESSIONS:
            runs = list(p.schedule(name, session))
            assert len(runs) == 21 and len(set(x[2] for x in runs) - seen) == len(runs)
            seen.update(x[2] for x in runs)
            assert (
                len({tuple(m for i, m, _ in runs if i == b) for b in range(1, 7)}) == 6
            )


def test_router_zero_vector_boundary_and_partial_batch():
    rng = np.random.default_rng(70)
    pred = rng.normal(size=(w.DIM, 35))
    correct = rng.integers(0, 2, size=(35, 2))
    x = rng.uniform(-1, 1, (37, w.DIM))
    x[0] = -1
    data = pred, correct
    expected = [w.check(r, data)["loss"] for r in x]
    np.testing.assert_array_equal(w.loss(x, *w.inputs(data), np), expected)
    np.testing.assert_array_equal(
        w.cpu_loss(x, *w.inputs(data), np.empty((w.POP, 35))), expected
    )
    assert w.check(x[0], data) == w.check(np.zeros(w.DIM), data)
    pred[:] = 0.15
    assert (
        w.loss(x, *w.inputs(data), np) == 3 * 35 + 20 * (35 - correct[:, 1].sum())
    ).all()

    assert all(w.check(r, data)["strong"] == 35 for r in x)


def test_reference_state_and_instrumentation():
    rng = np.random.default_rng(42)
    data = rng.uniform(-0.2, 0.5, (w.DIM, 306)), rng.integers(2, size=(306, 2))
    engine = Engine("numpy")
    for case in ("routing", "ties", "sphere"):
        assert not any(parity(engine, data, case).values())
    plain, trace, events = [
        engine.measure(data, 99, mode) for mode in ("plain", "trace", "events")
    ]
    assert plain["position"] == trace["position"] == events["position"]
    assert tuple(row[0] for row in trace["trace"]) == p.CHECKS
    assert trace["trace"][-1][1:] == [trace["loss"], trace["ms"]]


def test_common_tape_gate_and_profile():
    data = e.read(e.DATA / "diagnostics.json")
    assert e.profile(data) == (e.DATA / "profile.md").read_text(encoding="utf-8")
    fields = data["results"]["pool-compiled"]["errors"]["routing"]
    fields["values"] = 1e-14
    with pytest.raises(ValueError, match="Numerical"):
        e.gate(data)
    fields["values"] = 0
    fields["velocities"] = 2 * p.ATOL
    with pytest.raises(ValueError, match="Numerical"):
        e.gate(data)


def test_memory_and_annotation_errors_block_timing():
    data = e.read(e.DATA / "diagnostics.json")
    run = data["results"]["arc-eager"]["passes"][0]
    run["peak"] = p.MEMORY + 1
    with pytest.raises(ValueError, match="peak"):
        e.gate(data)
    run["peak"] = p.MEMORY
    run["activity"]["ms"] += 1
    with pytest.raises(ValueError, match="double-counted"):
        e.gate(data)


def test_deadline_is_inclusive_and_misses_cost_the_horizon():
    def attempt(time, loss):
        return dict(trace=[[512, loss, time]], seed=0, ms=time, loss=loss, peak=1)

    target = p.TARGET["arc"]
    on_time = attempt(50, target)
    late = attempt(50.001, target)
    miss = attempt(3, target + 1)
    scores = {0: {"final": {"loss": 10}, "first": {"loss": 11}}}
    assert analysis.timely(on_time, "arc") == 50
    assert analysis.timely(late, "arc") is None
    zero = analysis.stats([late, miss], "arc", scores)
    assert (zero["late"], zero["hits"], zero["time"], zero["delivered"]) == (
        1,
        0,
        50,
        None,
    )
    rare = analysis.stats([attempt(1, target), miss, miss], "arc", scores)
    reliable = analysis.stats([attempt(20, target)] * 3, "arc", scores)
    assert rare["full"] < reliable["full"] and rare["time"] > reliable["time"]


def test_crossover_charges_only_incremental_startup():
    methods = {
        "numpy": dict(full=10, startup=0),
        "eager": dict(full=8, startup=3),
        "compiled": dict(full=5, startup=13),
    }
    assert analysis.crossover(methods) == ("eager", 4)
    methods["compiled"]["full"] = 8
    assert analysis.crossover(methods) == ("eager", None)


def test_archive_replays_and_keeps_cold_separate():
    sessions, holdout, diagnostics, scores = analysis.load()
    assert len(scores) == 84
    for name, value in report.render().items():
        assert value == (e.DATA / name).read_text(encoding="utf-8")
    svg = ElementTree.fromstring(report.figure(sessions))
    assert len(svg.findall(".//{*}path/{*}title")) == 6
    sessions[0]["rows"][0]["seed"] += 1
    with pytest.raises(ValueError, match="schedule"):
        results.validate(sessions, diagnostics)
    with pytest.raises(ValueError, match="Stale"):
        results.check_scores(sessions, holdout)


def test_incomplete_or_inconsistent_logs_cannot_support_a_decision():
    sessions, holdout, diagnostics, _ = analysis.load()
    with pytest.raises(ValueError):
        results.validate(sessions[:-1], diagnostics)
    holdout[0]["rows"][0]["final"]["loss"] += 1
    with pytest.raises(ValueError, match="holdout loss"):
        results.check_scores(sessions, holdout)
    row = sessions[0]["rows"][0]
    with pytest.raises(ValueError, match="checkpoint"):
        results.validate_row(dict(row, trace=row["trace"][:-1]), "arc")
    with pytest.raises(ValueError, match="compilation"):
        results.validate_row(dict(row, compiler_ms=[]), "arc")
    row["trace"][1][2] = float("nan")
    with pytest.raises(ValueError, match="checkpoint"):
        results.validate_row(row, "arc")


def test_interface_requires_one_method_to_pass_every_session_and_panel():
    baseline = dict(adjusted=25, hits=3, test=100)
    for size, n in w.TEST.items():
        boundary = dict(adjusted=20, hits=3, test=100 + 0.005 * 20 * n)
        assert analysis.comparison(size, baseline, boundary)[-1]
        for change in (
            dict(adjusted=20.001),
            dict(hits=2),
            dict(test=boundary["test"] + 0.01),
        ):
            assert not analysis.comparison(size, baseline, boundary | change)[-1]
    faster = baseline | dict(adjusted=19)
    methods = {
        (size, s): dict(numpy=baseline, eager=faster, compiled=baseline)
        for size in w.SIZES
        for s in p.SESSIONS
    }
    assert analysis.eligible(methods) == ["eager"]
    methods["pool", 1].update(eager=baseline, compiled=faster)
    assert analysis.eligible(methods) == []


def test_repeat_paths_are_fresh_and_matched_after_timing():
    from copy import deepcopy

    seen = {
        seed
        for size in w.SIZES
        for sid in p.SESSIONS
        for _, _, seed in p.schedule(size, sid)
    }
    for size in w.SIZES:
        for sid in p.SESSIONS:
            runs = list(p.schedule(size, sid, repeat=True))
            assert seen.isdisjoint(seed for _, _, seed in runs)
            seen.update(seed for _, _, seed in runs)
            pairs = list(p.pairs(size, sid))
            assert sorted(seed for seed, _ in pairs) == sorted(
                seed for b, k, seed in runs if b and k != "numpy"
            )
            assert sum(order[0] == "compiled" for _, order in pairs) == 6
    trace = [[n, 123, i + 1] for i, n in enumerate(p.CHECKS)]
    session = dict(
        size=size,
        session=sid,
        rows=[dict(seed=seed, trace=trace) for seed, _ in pairs],
        pairs=[
            dict(
                seed=seed,
                runs=[dict(method=k, trace=deepcopy(trace), peak=1) for k in order],
            )
            for seed, order in pairs
        ],
    )
    e.validate_pairs(session)
    session["pairs"][0]["runs"][0]["trace"][1][1] += 1
    with pytest.raises(ValueError, match="Divergent"):
        e.validate_pairs(session)


def test_one_complete_block_can_change_the_screen():
    sessions, _, _, scores = analysis.load()
    s = sessions[2]
    all_rows = analysis.summary([s], scores)["pool", 0]
    reduced = list(analysis.leave_one_out(s, scores))
    assert len(reduced) == 6 and all(m["numpy"]["n"] == 5 for m in reduced)
    assert all(m["compiled"]["cold"] == all_rows["compiled"]["cold"] for m in reduced)
    assert analysis.comparison("pool", all_rows["numpy"], all_rows["eager"])[-1]
    assert analysis.comparison("pool", reduced[4]["numpy"], reduced[4]["eager"])[0] < 0


def test_projected_cost_includes_both_first_uses_once():
    from statistics import mean

    methods = {
        "numpy": dict(cold=20, full_runs=[8, 8, 8]),
        "eager": dict(cold=100, full_runs=[10, 10, 10]),
        "compiled": dict(cold=33, full_runs=[5, 5, 20]),
    }
    # The full-use costs by median are 12+8N and 28+5N.
    assert analysis.projection(methods, median) == ("numpy", 6, 2.984)
    assert analysis.projection(methods, mean) == ("numpy", None, -2.011)


def test_archive_payback_sensitivity():
    s, _, _, scores = analysis.load()
    from statistics import mean

    methods = analysis.summary(s, scores)
    for sid, by_med, by_mean in [(0, 1305, 1337), (1, 662, 861)]:
        assert analysis.projection(methods["pool", sid], median)[1] == by_med
        assert analysis.projection(methods["pool", sid], mean)[1] == by_mean
        assert analysis.projection(methods["arc", sid], mean)[1] is None


def test_exact_cost_parity_includes_equality():
    methods = {
        "numpy": dict(full=17.3, startup=0),
        "eager": dict(full=25, startup=1),
        "compiled": dict(full=17.1, startup=10000),
    }
    assert analysis.crossover(methods) == ("numpy", 50000)
    methods["compiled"]["startup"] += 0.000001
    assert analysis.crossover(methods) == ("numpy", 50001)


def test_payback_is_the_first_affordable_search():
    from fractions import Fraction
    from statistics import mean

    sessions, _, _, scores = analysis.load()
    for methods in analysis.summary(sessions, scores).values():
        for estimator in (mean, median):
            alt, count, _ = analysis.projection(methods, estimator)

            def cost(name, n):
                row = methods[name]
                durations = [round(t * 10**6) for t in row["full_runs"]]
                durations.sort()
                warm = (
                    Fraction(sum(durations), len(durations))
                    if estimator == mean
                    else Fraction(sum(durations[2:4]), 2)
                )
                return max(round(row["cold"] * 10**6), warm) + (n - 1) * warm

            if count is not None:
                assert cost("compiled", count) <= cost(alt, count)
                assert count == 1 or cost("compiled", count - 1) > cost(alt, count - 1)


def test_scoring_stops_before_holdout_on_any_change(tmp_path, monkeypatch):
    sessions, _, profile, _ = analysis.load()

    def refuse_access(*args, **kwargs):
        pytest.fail("Test inputs requested before validation finished")

    monkeypatch.setattr(w, "prepare", refuse_access)

    def store(name, value):
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")

    store("profile.json", profile)
    frozen = results.receipt(sessions)
    store("freeze.json", frozen)
    key = e.digest(frozen)
    store("measurements.json", sessions)
    with pytest.raises(ValueError, match="frozen"):
        results.score(tmp_path, "wrong")
    monkeypatch.setattr(w, "load", lambda *_: (np.zeros((16, 306)), np.zeros((306, 2))))
    with pytest.raises(ValueError, match="inputs"):
        results.score(tmp_path, key)
    sessions[0]["rows"][0]["position"] = [0.0] * w.DIM
    store("measurements.json", sessions)
    with pytest.raises(ValueError, match="frozen"):
        results.score(tmp_path, key)
    store("freeze.json", results.receipt(sessions))
    with pytest.raises(ValueError, match="frozen"):
        results.score(tmp_path, key)


def test_validation_recomputes_selected_points_and_baselines(monkeypatch):
    rng = np.random.default_rng(42)
    panel = (rng.random((16, 100)), rng.integers(0, 2, (100, 2)))
    monkeypatch.setattr(w, "load", lambda *_: panel)
    pilot = w.pilot(panel)
    monkeypatch.setattr(results, "read", lambda _: dict.fromkeys(w.SIZES, pilot))
    monkeypatch.setattr(p, "VALIDATION", dict.fromkeys(w.SIZES, w.identity(panel)))
    row = dict(
        position=[0.0] * 16,
        loss=pilot["uniform"],
        trace=[[512, 0, 1.0]],
        first=[0.0] * 16,
    )
    sessions = [dict(size="arc", rows=[row])]
    with pytest.raises(ValueError, match="first crossing"):
        results.check_selection(sessions, None)
    row["loss"] += 1
    with pytest.raises(ValueError, match="search result"):
        results.check_selection(sessions, None)
    pilot["single"][0] += 1
    with pytest.raises(ValueError, match="baselines"):
        results.check_selection(sessions, None)


def test_equal_loss_does_not_hide_a_different_profiler_point():
    from benchmarks.gpu.population import Result
    from benchmarks.gpu.quality.engine import verify_replay

    expected = dict(loss=1, position=[0.0] * w.DIM)
    result = Result(np.zeros(w.DIM), 1, w.BUDGET, 0)
    verify_replay(result, expected)
    with pytest.raises(ValueError, match="Profiler"):
        verify_replay(result._replace(position=np.ones(w.DIM)), expected)


@pytest.mark.gpu
def test_cuda_refresh_matches_cpu_and_keeps_tail_graph():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("triton")
    from benchmarks.gpu.quality.diagnostics import check_refresh

    rng = np.random.default_rng(59)
    data = (
        rng.uniform(-0.2, 0.5, (w.DIM, 306)),
        rng.integers(2, size=(306, 2), dtype=np.int8),
    )
    eager, compiled = Engine("eager"), Engine("compiled")
    for engine in (eager, compiled):
        assert parity(engine, data, "routing")["values"] == 0
        assert parity(engine, data, "ties")["g_best"] == 0
    assert compiled.compile_ms
    assert check_refresh(eager, data) == check_refresh(compiled, data)
    left, right = [engine.measure(data, 731, "trace") for engine in (eager, compiled)]
    assert [t[:2] for t in left["trace"]] == [t[:2] for t in right["trace"]]
    assert not right["compiler_ms"] and right["trace"][-1][0] % w.POP == 37


def test_report_loads_relative_or_relocated_archive_and_rejects_ambiguity(
    tmp_path, monkeypatch
):
    from shutil import copyfile

    expected = report.render()
    monkeypatch.chdir(e.DATA.parent)
    assert report.render(Path("data")) == expected
    for name in ("measurements.json", "holdout.json", "diagnostics.json"):
        copyfile(e.DATA / name, tmp_path / name)
    assert report.render(tmp_path) == expected
    copyfile(e.DATA / "diagnostics.json", tmp_path / "profile.json")
    with pytest.raises(ValueError, match="exactly one"):
        report.render(tmp_path)
    (tmp_path / "diagnostics.json").unlink()
    assert report.render(tmp_path) == expected
    (tmp_path / "profile.json").unlink()
    with pytest.raises(ValueError, match="exactly one"):
        report.render(tmp_path)


def test_repeat_archive_and_primary_do_not_pool_searches():
    directory = e.DATA / "repeat"
    sessions, holdout, profile, scores = analysis.load(directory)
    prior = analysis.load()[3]
    assert len(scores) == 84 and scores.keys().isdisjoint(prior)
    assert sum(len(s["pairs"]) for s in sessions) == 48
    for name, value in report.render(directory).items():
        assert value == (directory / name).read_text(encoding="utf-8")
    assert all(
        len(profile["results"][size + "-compiled"]["refresh_bases"]) == 8
        for size in w.SIZES
    )
    profile["results"]["pool-compiled"]["refresh_bases"].pop()
    with pytest.raises(ValueError, match="refresh"):
        e.gate(profile)
    holdout[0]["freeze"] = "stale"
    with pytest.raises(ValueError, match="receipt"):
        results.check_scores(sessions, holdout)
