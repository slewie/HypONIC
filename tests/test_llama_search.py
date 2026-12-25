from itertools import product

import pytest

from benchmarks.llama_cpp import experiment as exp
from benchmarks.llama_cpp import report


@pytest.mark.unit
def test_parameterization_is_bijective():
    axes = {k: range(len(v)) for k, v in exp.AXES.items()}
    codes = [exp.decode(dict(zip(axes, x))) for x in product(*axes.values())]
    assert sorted(codes) == list(range(96))
    assert len(set(exp.SMALL)) == 8


def simulate(tmp_path):
    class Session:
        root = tmp_path

        def measure(self, key, setting, profile):
            # One run has no feasible trial, one other has a slower clock.
            status = "timeout" if key.startswith("search-random-11-") else "ok"
            cost_s = 4 if key.startswith("search-tpe-29-") else 1
            return dict(
                status=status,
                tg=350,
                pp=11000,
                ram=400,
                vram=600,
                cost_s=cost_s,
                steady_s=0.6,
                setup_s=0.4,
                warmup_s=0.1,
                wall_s=1,
            )

    session = Session()
    rows = exp.searches(session)
    points = {best["point"] for *_, best in exp.checkpoints(rows) if best}
    return rows + exp.repeat(
        session, points | set(exp.SMALL), "confirm", exp.runner.SHORT, 852
    )


@pytest.mark.integration
def test_matched_time_failures_and_replay(tmp_path):
    rows = simulate(tmp_path)
    assert simulate(tmp_path) == rows
    exp.write_csv(tmp_path / "short.csv", rows)
    saved = report.read_csv(tmp_path / "short.csv")
    cases, checks = report.selection(saved)
    assert len(cases) == 27
    assert checks[-1]["ok"]
    assert all(best is None for m, s, _, _, best in cases if (m, s) == ("random", 11))
    assert all(
        len(traj) < 10 for m, s, k, traj, _ in cases if (m, s, k) == ("tpe", 29, "time")
    )
    groups = exp.groups(saved)
    assert all(len(traj) == 20 for traj in groups.values())
    assert len({r["point"] for r in groups["random", 29]}) == 20
    assert report.hits(groups["random", 11], 0) is None
    summary = report.report(saved)
    assert "| search | timeout | 20 | 20.00 |" in summary
    assert "| random | 11 | 20 | 20 | — |" in summary
    with pytest.raises(ValueError, match="Incomplete default controls"):
        report.selection(saved[1:])
    with pytest.raises(ValueError, match="Incomplete repeat"):
        report.selection(saved[:-1])
    with pytest.raises(ValueError, match="Incomplete trajectory"):
        report.selection(saved[:2] + saved[3:])


@pytest.mark.unit
def test_all_confirmations_must_pass():
    rows = [
        dict(seed=i, pp=11000, tg=tg, status="ok", cost_s=2, ram=800, vram=900)
        for i, tg in enumerate([340, 380, 360])
    ]
    stable = report.summarize(rows)
    assert stable["tg"] == 360 and stable["cost"] == 6
    rows[0].update(status="unknown_memory", ram=None)
    invalid = report.summarize(rows)
    assert not invalid["ok"] and "ram" not in invalid
    assert report.delta(invalid, stable) == "—"


@pytest.mark.unit
def test_cannot_credit_missing_memory(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text(
        "status,point,cost_s,pp,tg,ram,vram\nok,0,2,13000,300,800,\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Inconsistent eligibility"):
        report.read_csv(path)


@pytest.mark.integration
def test_short_report_rebuilds_from_public_measurements():
    root = report.ROOT
    rows = report.read_csv(root / "short.csv")
    assert report.report(rows) == (root / "results.md").read_text(encoding="utf-8")
    assert all(r["cost_s"] >= r["wall_s"] > 0 for r in rows)
    for r in rows:
        if r["status"] == "ok":
            for metric in ("tg", "pp"):
                assert r[metric + "_min"] <= r[metric] <= r[metric + "_max"]


@pytest.mark.unit
def test_elapsed_time_covers_each_attempt():
    rows = report.read_csv(report.ROOT / "short.csv")
    for row in rows:
        if row["method"] == "tpe" and row["seed"] == 29:
            row["elapsed_s"] *= 0.001
    with pytest.raises(ValueError, match="tpe seed 29 call 1"):
        report.selection(rows)


@pytest.mark.integration
def test_verify_throughput_proposals():
    rows = report.read_csv(report.ROOT / "short.csv")
    report.verify_trajectories(rows)
    row = next(r for r in rows if r["method"] == "tpe")
    row["point"] = (row["point"] + 1) % 96
    with pytest.raises(ValueError, match="Trajectory mismatch: tpe"):
        report.verify_trajectories(rows)
