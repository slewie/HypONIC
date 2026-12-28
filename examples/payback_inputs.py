"""Convert records from one study or exported run without asking for more trials."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .payback import Check, Receipt, account, integer, project


def _complete(rows, expected_trials):
    """Check numbered trials after redelivery, without allocating up to max(ID)."""
    if not rows:
        raise ValueError("No recorded trials for this run")
    for number in range(len(rows)):
        if number not in rows:
            raise ValueError(f"Missing trial-{number} in the recorded run")
    if expected_trials is not None:
        expected = integer(expected_trials, "expected_trials")
        if expected != len(rows):
            raise ValueError(
                f"Expected {expected} trials, found {len(rows)} distinct IDs"
            )
    return [rows[i] for i in range(len(rows))]


def _search_rows(records, unit, zero_ids, unsent_ids, expected_trials):
    unsent_ids = {integer(i, "confirmed unsent ID") for i in unsent_ids}
    zero_ids = {integer(i, "confirmed zero ID") for i in zero_ids}
    rows = {}
    for i, status, evaluated, cost, reserved in records:
        i = integer(i, "trial ID")
        key = f"trial-{i}"
        if i in rows:
            raise ValueError(f"{key}: duplicate stored trial")
        reserved = integer(reserved, f"{key} reserved")
        if status in ("pending", "unknown") or reserved:
            raise ValueError(f"{key}: reconcile the outstanding reservation")
        if status not in ("completed", "failed", "cancelled", "timeout", "cached"):
            raise ValueError(f"{key}: invalid trial state")
        if type(evaluated) is not bool:
            raise ValueError(f"{key}: expected a boolean evaluated flag")
        if cost is None:
            raise ValueError(f"{key}: missing cost")
        cost = integer(cost, f"{key} cost")
        if status == "cached":
            if cost or evaluated is not False:
                raise ValueError(f"{key}: inconsistent cache hit")
        elif evaluated is False:
            if cost or status == "completed":
                raise ValueError(f"{key}: inconsistent evaluation record")
            # After an invalid reply an unjournaled Study may mark dispatched
            # work as cancelled. Only the executor can confirm non-dispatch.
            if i not in unsent_ids:
                raise ValueError(
                    f"{key}: confirm non-dispatch in unsent_ids or supply manual receipts"
                )
            unsent_ids.remove(i)
            status = "unsent"
        elif not cost:
            # An unpriced Study also stores 0 when a cost was omitted.
            if i not in zero_ids:
                raise ValueError(
                    f"{key}: confirm a free evaluation in zero_ids or supply manual receipts"
                )
            zero_ids.remove(i)
        rows[i] = Receipt(key, "search", status, cost, unit)
    if unsent_ids:
        raise ValueError(f"Unmatched unsent_ids: {sorted(unsent_ids)}")
    if zero_ids:
        raise ValueError(f"Unmatched zero_ids: {sorted(zero_ids)}")
    return _complete(rows, expected_trials)


def study_receipts(study, *, unit, zero_ids=(), unsent_ids=(), expected_trials=None):
    """Read the public trial snapshot. The caller supplies the recorded cost unit."""
    return _search_rows(
        ((t.id, t.status, t.evaluated, t.cost, t.reserved) for t in study.trials),
        unit,
        zero_ids,
        unsent_ids,
        expected_trials,
    )


def journal_receipts(
    path, run_id, *, unit, zero_ids=(), unsent_ids=(), expected_trials=None
):
    """Read the existing SQLite trial format from a closed journal, without binding a Study."""

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a nonempty string")

    def records(db):
        # Read the run and its trials in a single snapshot. Orphaned rows
        # cannot establish that the requested search exists.
        query = """
            SELECT id, status, reply FROM trials JOIN runs USING (run_id)
            WHERE run_id = ? ORDER BY id
        """
        for i, status, reply in db.execute(query, (run_id,)):
            try:
                fields = json.loads(reply)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"trial-{i}: invalid journal reply") from exc
            if not isinstance(fields, dict):
                raise ValueError(f"trial-{i}: expected a journal object")
            for name in ("status", "evaluated", "cost", "reserved"):
                if name not in fields:
                    raise ValueError(f"trial-{i}: missing {name} in journal reply")
            if status != fields["status"]:
                raise ValueError(f"trial-{i}: conflicting journal state")
            yield i, status, fields["evaluated"], fields["cost"], fields["reserved"]

    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        return _search_rows(records(db), unit, zero_ids, unsent_ids, expected_trials)


def optuna_receipts(rows, *, expected_trials=None):
    """Read JSON records with number, state and executor-supplied user_attrs."""
    states = {"COMPLETE": "completed", "FAIL": "failed", "PRUNED": "pruned"}
    confirmations = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(
                "Supply exported records with number, state and user_attrs"
            )
        number = integer(row.get("number"), "trial number")
        key = f"trial-{number}"
        state = row.get("state")
        if not isinstance(state, str) or state not in states:
            raise ValueError(f"{key}: expected a finished trial")
        attrs = row.get("user_attrs")
        if not isinstance(attrs, dict) or type(attrs.get("dispatched")) is not bool:
            raise ValueError(f"{key}: supply dispatched as a boolean")
        unit = attrs.get("unit")
        if attrs.get("cost") is None or not isinstance(unit, str) or not unit.strip():
            raise ValueError(f"{key}: supply the confirmed cost and unit")
        cost = integer(attrs["cost"], f"{key} cost")
        if not attrs["dispatched"] and (state not in ("FAIL", "PRUNED") or cost):
            raise ValueError(
                f"{key}: unsent proposals require FAIL or PRUNED and zero cost"
            )
        confirmation = state, attrs["dispatched"], cost, unit
        if number in confirmations and confirmations[number] != confirmation:
            raise ValueError(f"{key}: conflicting confirmation")
        confirmations[number] = confirmation

    records = _complete(confirmations, expected_trials)
    return [
        Receipt(f"trial-{i}", "search", states[state] if sent else "unsent", cost, unit)
        for i, (state, sent, cost, unit) in enumerate(records)
    ]


def main():
    # Example export. The second proposal failed before dispatch.
    rows = [
        {
            "number": 0,
            "state": "COMPLETE",
            "user_attrs": {"dispatched": True, "cost": 6, "unit": "ms"},
        },
        {
            "number": 1,
            "state": "FAIL",
            "user_attrs": {"dispatched": False, "cost": 0, "unit": "ms"},
        },
        {
            "number": 2,
            "state": "FAIL",
            "user_attrs": {"dispatched": True, "cost": 3, "unit": "ms"},
        },
        {
            "number": 3,
            "state": "COMPLETE",
            "user_attrs": {"dispatched": True, "cost": 5, "unit": "ms"},
        },
    ]
    checks = [
        Receipt("check-A", "check", "completed", 4, "ms"),
        Receipt("check-B", "check", "completed", 6, "ms"),
    ]
    bill = account(optuna_receipts(rows) + checks, unit="ms", switch=8)
    for n in (5, 16, 17):
        decision = project(bill, Check(3, "ms"), Check(1, "ms"), n)
        print(
            f"{n} requests | paid {bill.paid} ms | {decision.action} | total {decision.chosen} ms | net vs skip {decision.skip - decision.chosen} ms"
        )


if __name__ == "__main__":
    main()
