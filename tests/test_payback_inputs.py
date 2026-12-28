"""The same paid work from manual, HypONIC and exported Optuna records."""

import asyncio
import json
import sqlite3
from contextlib import closing
from copy import deepcopy

import numpy as np
import pytest

import hyponic as hp
from examples.payback import Check, Receipt, account, project
from examples.payback_inputs import journal_receipts, optuna_receipts, study_receipts

pytestmark = pytest.mark.integration


def manual():
    return [
        Receipt(f"trial-{i}", "search", state, amount, "ms")
        for i, (state, amount) in enumerate(
            [("completed", 6), ("unsent", 0), ("failed", 3), ("completed", 5)]
        )
    ]


def record(study):
    for receipt in manual():
        (t,) = study.ask()
        if receipt.status == "completed":
            study.tell(t.id, 9999, cost=receipt.cost)
        else:
            study.tell(
                t.id,
                status="cancelled" if receipt.status == "unsent" else "failed",
                cost=receipt.cost,
            )
    return study


def optuna_export():
    import optuna

    study = optuna.create_study()
    for r in manual():
        attrs = dict(dispatched=r.status != "unsent", cost=r.cost, unit=r.unit)
        ok = r.status == "completed"
        state = optuna.trial.TrialState.COMPLETE if ok else optuna.trial.TrialState.FAIL
        study.add_trial(
            optuna.trial.create_trial(
                state=state, value=9999 if ok else None, user_attrs=attrs
            )
        )
    return json.loads(
        json.dumps(
            [
                dict(number=t.number, state=t.state.name, user_attrs=t.user_attrs)
                for t in study.get_trials()
            ]
        )
    )


def test_identical_bills_and_decisions_without_objective_or_mutation():
    study = record(hp.Study({"x": range(5)}, method="random", max_evals=4, seed=7))
    before = study.trials
    rows = optuna_export()
    copy = deepcopy(rows)

    def decide(records):
        checks = [
            Receipt(f"check-{i}", "check", "completed", amount, "ms")
            for i, amount in enumerate([4, 6])
        ]
        bill = account(records + checks, unit="ms", switch=8)
        return project(bill, Check(3, "ms"), Check(1, "ms"), 17)

    ref = decide(manual())
    assert (ref.bill.paid, ref.whole_from, ref.switch_from, ref.chosen) == (
        24,
        17,
        5,
        49,
    )
    for converted in (
        study_receipts(study, unit="ms", unsent_ids=[1]),
        optuna_receipts(reversed(rows)),
    ):
        assert decide(converted) == ref
    assert study.trials == before and rows == copy


def test_unpriced_study_needs_confirmation_even_if_score_is_known():
    study = hp.Study({"x": [1]}, method="random", max_evals=1)
    (t,) = study.ask()
    with pytest.raises(ValueError, match="trial-0.*reservation"):
        study_receipts(study, unit="ms")
    study.tell(t.id, 100)
    with pytest.raises(ValueError, match="trial-0.*zero_ids"):
        study_receipts(study, unit="ms")
    assert study_receipts(study, unit="ms", zero_ids=[0])[0].cost == 0
    with pytest.raises(ValueError, match="Unmatched"):
        study_receipts(study, unit="ms", zero_ids=[0, 5])


def test_read_only_snapshot_of_existing_journal_selects_one_run(tmp_path):
    path = tmp_path / "old #1.sqlite"

    def start(name):
        return hp.Journal(
            path,
            run_id=name,
            versions=dict(data="d", model="m", evaluator="e"),
            cost_bound=10,
        )

    with start("first") as log:
        study = record(
            hp.Study({"x": range(5)}, method="random", max_evals=4, seed=7, journal=log)
        )
        assert log.budget.confirmed == 14
    with start("second") as log:
        hp.Study({"x": [1]}, method="random", max_evals=1, journal=log).ask()
    before = path.read_bytes()
    with pytest.raises(ValueError, match="trial-1.*unsent_ids"):
        journal_receipts(path, "first", unit="ms")
    assert (
        journal_receipts(path, "first", unit="ms", unsent_ids=[1])
        == manual()
        == study_receipts(study, unit="ms", unsent_ids=[1])
    )
    with pytest.raises(ValueError, match="reservation"):
        journal_receipts(path, "second", unit="ms")
    with pytest.raises(ValueError, match="No recorded"):
        journal_receipts(path, "other", unit="ms")
    assert path.read_bytes() == before
    for convert, args in [
        (study_receipts, (study,)),
        (journal_receipts, (path, "first")),
    ]:
        with pytest.raises(ValueError, match="Expected 5 trials, found 4"):
            convert(*args, unit="ms", unsent_ids=[1], expected_trials=5)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DELETE FROM trials WHERE run_id='first' AND id=2")
    with pytest.raises(ValueError, match="Missing trial-2"):
        journal_receipts(path, "first", unit="ms", unsent_ids=[1])


def test_export_requires_billing_facts_and_completed_states():
    r = optuna_export()[0]
    r.update(value=10, duration=8)
    with pytest.raises(ValueError, match="trial number"):
        optuna_receipts([{**r, "number": np.timedelta64(0, "ns")}])
    for changes, match in [
        ({"cost": None}, "cost"),
        ({"dispatched": None}, "dispatched"),
        ({"dispatched": False}, "unsent"),
        ({"unit": "us"}, "unit"),
        ({"cost": np.inf}, "cost"),
    ]:
        attrs = {**r["user_attrs"], **changes}
        with pytest.raises(ValueError, match="trial-0.*" + match):
            account(optuna_receipts([{**r, "user_attrs": attrs}]), unit="ms", switch=0)
    for state in ("WAITING", "RUNNING"):
        with pytest.raises(ValueError, match="finished"):
            optuna_receipts([{**r, "state": state}])


def test_wrong_input_shape_identifies_the_required_conversion():
    with pytest.raises(ValueError, match="Receipt"):
        account([{"cost": 6}], unit="ms", switch=0)
    with pytest.raises(ValueError, match="Bill"):
        project(manual(), Check(3, "ms"), Check(1, "ms"), 5)
    with pytest.raises(ValueError, match="user_attrs"):
        optuna_receipts({"number": 0, "state": "COMPLETE"})


def test_dispatched_work_can_look_unsent_after_a_rejected_reply():
    study = hp.Study({"x": [1]}, method="random", max_evals=1)
    receipts = []

    async def evaluate(trial):
        receipts.append(Receipt(f"trial-{trial.id}", "search", "failed", 16, "ms"))
        return hp.Measurement(8, 16, constraints=(1,))

    with pytest.raises(ValueError, match="Declare limits"):
        asyncio.run(study.run_async(evaluate, pass_trial=True, n_workers=1))
    with pytest.raises(ValueError, match="trial-0.*unsent_ids"):
        study_receipts(study, unit="ms")
    bill = account(receipts, unit="ms", switch=0)
    assert project(bill, Check(3, "ms"), Check(1, "ms"), 5).whole_from == 9


def test_non_dispatch_and_zero_price_require_distinct_confirmations():
    study = hp.Study({"x": range(3)}, method="random", max_evals=3)
    for kwargs in (dict(duration=0.4), dict(cost=3), dict(cost=0, evaluated=True)):
        (t,) = study.ask()
        study.tell(t.id, status="cancelled", **kwargs)
    with pytest.raises(ValueError, match="trial-0.*unsent_ids"):
        study_receipts(study, unit="ms", zero_ids=[0, 2])
    with pytest.raises(ValueError, match="trial-2.*zero_ids"):
        study_receipts(study, unit="ms", unsent_ids=[0])
    with pytest.raises(ValueError, match="Unmatched unsent_ids"):
        study_receipts(study, unit="ms", unsent_ids=[0, 1], zero_ids=[2])
    rows = study_receipts(study, unit="ms", unsent_ids=[0], zero_ids=[2])
    assert [(r.status, r.cost) for r in rows] == [
        ("unsent", 0),
        ("cancelled", 3),
        ("cancelled", 0),
    ]


def test_export_completeness_uses_distinct_numbers_and_an_external_count():
    rows = optuna_export()
    assert optuna_receipts(reversed(rows * 2), expected_trials=4) == manual()
    with pytest.raises(ValueError, match="Missing trial-0"):
        optuna_receipts(rows[1:])
    for missing in (rows[:2] + rows[3:], [rows[0], rows[1], rows[0], rows[3]]):
        with pytest.raises(ValueError, match="Missing trial-2"):
            optuna_receipts(missing)
    with pytest.raises(ValueError, match="Expected 4 trials, found 3"):
        optuna_receipts(rows[:3] + [rows[0]], expected_trials=4)
    for conflict in (
        {"state": "PRUNED"},
        {"user_attrs": dict(dispatched=True, cost=7, unit="ms")},
    ):
        with pytest.raises(ValueError, match="trial-2.*conflicting"):
            optuna_receipts(rows + [{**rows[2], **conflict}])


def test_journal_requires_exact_run_and_intact_accounting_fields(tmp_path):
    path = tmp_path / "runs.sqlite"
    for name, cost in [("1", 6), ("01", 2)]:
        with hp.Journal(
            path, run_id=name, versions=dict(data="d", model="m", evaluator="e")
        ) as log:
            study = hp.Study({"x": [1]}, method="random", max_evals=1, journal=log)
            (t,) = study.ask()
            study.tell(t.id, 1, cost=cost)
    before = path.read_bytes()
    for name in (True, 1, 1.0, None, " "):
        with pytest.raises(ValueError, match="run_id"):
            journal_receipts(path, name, unit="ms")
    assert [journal_receipts(path, k, unit="ms")[0].cost for k in ("1", "01")] == [6, 2]
    assert path.read_bytes() == before

    with closing(sqlite3.connect(path)) as db:
        fields = json.loads(
            db.execute("SELECT reply FROM trials WHERE run_id='1'").fetchone()[0]
        )
        for bad, reason in [
            ("invalid", "invalid"),
            ("[]", "object"),
            (json.dumps({**fields, "status": "failed"}), "conflicting"),
            (json.dumps({**fields, "reserved": False}), "reserved"),
            (json.dumps({**fields, "evaluated": None}), "evaluated"),
        ] + [
            (json.dumps({k: v for k, v in fields.items() if k != field}), field)
            for field in ("status", "reserved", "evaluated", "cost")
        ]:
            with db:
                db.execute("UPDATE trials SET reply=? WHERE run_id='1'", (bad,))
            with pytest.raises(ValueError, match="trial-0.*" + reason):
                journal_receipts(path, "1", unit="ms")
        with db:
            db.execute("DELETE FROM runs WHERE run_id='01'")
        with pytest.raises(ValueError, match="No recorded"):
            journal_receipts(path, "01", unit="ms")


def test_optuna_pruning_before_and_after_dispatch():
    import optuna

    study = optuna.create_study()
    for sent, cost in [(False, 0), (True, 7), (True, 0)]:
        trial = study.ask()
        trial.set_user_attr("dispatched", sent)
        trial.set_user_attr("cost", cost)
        trial.set_user_attr("unit", "ms")
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    exported = [
        dict(number=t.number, state=t.state.name, user_attrs=t.user_attrs)
        for t in study.get_trials()
    ]
    rows = optuna_receipts(exported, expected_trials=3)
    assert [(r.status, r.cost) for r in rows] == [
        ("unsent", 0),
        ("pruned", 7),
        ("pruned", 0),
    ]
    assert account(rows, unit="ms", switch=0).paid == 7
    # Redelivery with a different terminal state still conflicts, even if
    # both states would have become an unsent receipt.
    with pytest.raises(ValueError, match="trial-0.*conflicting"):
        optuna_receipts(exported + [{**exported[0], "state": "FAIL"}])
    exported[0]["user_attrs"]["cost"] = 1
    with pytest.raises(ValueError, match="trial-0.*unsent"):
        optuna_receipts(exported)


@pytest.mark.parametrize("bound", [None, 1])
def test_overrun_uses_the_confirmed_charge_even_with_no_reservation(tmp_path, bound):
    path = tmp_path / "overrun.sqlite"
    with hp.Journal(
        path,
        versions=dict(data="d", model="m", evaluator="e"),
        max_cost=4,
        cost_bound=bound,
    ) as log:
        study = hp.Study({"x": [1, 2]}, method="random", max_evals=2, journal=log)
        (trial,) = study.ask()
        study.tell(trial.id, status="unknown")
        assert log.budget.reserved == (bound or 0)
        with pytest.raises(ValueError, match="reservation"):
            study_receipts(study, unit="ms")
        study.tell(trial.id, 100, cost=5)
        assert log.budget.overrun and log.budget.reserved == 0
        assert log.budget.confirmed == 5
        records = study_receipts(study, unit="ms")
    assert journal_receipts(path, "default", unit="ms") == records
    assert account(records, unit="ms", switch=0).paid == 5
