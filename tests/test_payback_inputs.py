"""The same paid work from manual, HypONIC and exported Optuna records."""

import json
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
        study_receipts(study, unit="ms"),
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
    assert (
        journal_receipts(path, "first", unit="ms")
        == manual()
        == study_receipts(study, unit="ms")
    )
    with pytest.raises(ValueError, match="reservation"):
        journal_receipts(path, "second", unit="ms")
    with pytest.raises(ValueError, match="No recorded"):
        journal_receipts(path, "other", unit="ms")
    assert path.read_bytes() == before


def test_export_requires_billing_facts_and_completed_states():
    r = optuna_export()[0]
    r.update(value=10, duration=8)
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
