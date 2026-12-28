"""Account for one recorded search. All amounts use a single integer unit."""

from dataclasses import dataclass
from numbers import Integral
from operator import index


def integer(value, field, minimum=0):
    """Leave fixed-width arithmetic before adding charges or comparing times."""
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    # Some durations register as Integral and int() silently drops their unit.
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{field} must be an integer") from exc
    if value < minimum:
        raise ValueError(f"{field} must be at least {minimum}")
    return value


def _label(value, field):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"Provide a nonempty {field} without outer whitespace")


@dataclass(frozen=True)
class Receipt:
    """One executor confirmation. Use one key across redeliveries."""

    key: str
    stage: str
    status: str
    cost: int | None
    unit: str


@dataclass(frozen=True, kw_only=True)
class Bill:
    """Non-overlapping charges and a conditional deployment quote."""

    unit: str
    search: int
    switch: int
    check: int = 0
    calibration: int = 0

    def __post_init__(self):
        _label(self.unit, "unit")
        for field in ("search", "check", "calibration", "switch"):
            object.__setattr__(self, field, integer(getattr(self, field), field))

    @property
    def paid(self):
        return self.search + self.check + self.calibration


def account(receipts, *, unit, switch, parallel=False, search_elapsed=None):
    """Sum confirmed charges once. Parallel search uses one measured interval."""
    _label(unit, "unit")
    if type(parallel) is not bool or parallel != (search_elapsed is not None):
        raise ValueError("Supply search_elapsed exactly for parallel=True")
    totals = {"search": 0, "calibration": 0, "check": 0}
    seen = {}
    longest = 0
    for row in receipts:
        if not isinstance(row, Receipt):
            raise ValueError("Supply Receipt objects with confirmed costs and units")
        key = row.key
        _label(key, "receipt ID")
        if row.unit != unit:
            raise ValueError(f"{key}: expected unit {unit}")
        if not isinstance(row.stage, str) or row.stage not in totals:
            raise ValueError(f"{key}: invalid stage")
        if row.status in ("unknown", "pending") or row.cost is None:
            raise ValueError(f"{key}: reconcile unconfirmed charge before pricing")
        cost = integer(row.cost, f"{key} cost")
        if row.status in ("cached", "unsent"):
            if cost or row.stage != "search":
                raise ValueError(f"{key}: {row.status} requires a free search slot")
        elif row.status not in (
            "completed",
            "failed",
            "timeout",
            "cancelled",
            "pruned",
        ):
            raise ValueError(f"{key}: invalid status")
        # Compare normalized integers, including for mixed NumPy/Python inputs.
        confirmation = row.stage, row.status, cost
        if key in seen:
            if confirmation != seen[key]:
                raise ValueError(f"{key}: conflicting confirmation")
            continue
        seen[key] = confirmation
        totals[row.stage] += cost
        if row.stage == "search":
            longest = max(longest, cost)
    if not seen:
        raise ValueError("Supply receipts or an explicit Bill for known totals")
    if parallel:
        elapsed = integer(search_elapsed, "search_elapsed")
        if elapsed < longest:
            raise ValueError("search_elapsed cannot be shorter than a search trial")
        totals["search"] = elapsed
    return Bill(unit=unit, switch=switch, **totals)


@dataclass(frozen=True)
class Check:
    """One independent service cost. An explicit rejection can lack a reading."""

    rate: int | None
    unit: str
    eligible: bool = True

    def __post_init__(self):
        _label(self.unit, "unit")
        if type(self.eligible) is not bool:
            raise ValueError("Specify eligibility as a boolean")
        if self.rate is None:
            if self.eligible:
                raise ValueError("Missing independent service rate")
        else:
            object.__setattr__(self, "rate", integer(self.rate, "service rate"))


@dataclass(frozen=True)
class Projection:
    """A cost comparison for one fixed workload and horizon."""

    bill: Bill
    baseline: Check | None
    candidate: Check | None
    volume: int
    skip: int | None
    keep: int | None
    deploy: int | None
    whole_from: int | None
    switch_from: int | None
    action: str | None
    reason: str

    @property
    def chosen(self):
        if self.action is None:
            return None
        return self.deploy if self.action == "switch" else self.keep


def project(bill, baseline, candidate, volume, *, allow_switch=True):
    """Price one work unit repeatedly, with a separate deployment decision.

    None means no such setting. Only pass a different setting as candidate.
    Break-even fields describe strict cost savings, independent of policy.
    """
    if not isinstance(bill, Bill):
        raise ValueError("Supply a Bill or use account() to total the receipts")
    volume = integer(volume, "volume", 1)
    if type(allow_switch) is not bool:
        raise ValueError("Specify allow_switch as a boolean")

    def service(check, field):
        if check is None:
            return None
        if not isinstance(check, Check) or check.unit != bill.unit:
            raise ValueError(f"{field}: expected a Check in {bill.unit}")
        return volume * check.rate if check.eligible else None

    skip = service(baseline, "baseline")
    new = service(candidate, "candidate")
    keep = None if skip is None else bill.paid + skip
    deploy = None if new is None else bill.paid + bill.switch + new
    whole_from = switch_from = None
    action = None
    if skip is None and new is None:
        reason = "no eligible setting"
    elif skip is None:
        reason = "missing baseline" if baseline is None else "ineligible baseline"
    else:
        action = "keep"
        if new is None:
            reason = "no alternative" if candidate is None else "ineligible candidate"
        elif new >= skip:
            reason = "no lower rate"
        else:
            gain = baseline.rate - candidate.rate
            whole_from = (bill.paid + bill.switch) // gain + 1
            switch_from = bill.switch // gain + 1
            if not allow_switch:
                reason = "switch rule not met"
            elif deploy >= keep:
                reason = "switch fee not recovered"
            else:
                action = "switch"
                reason = "strict saving after payment"
    return Projection(
        bill,
        baseline,
        candidate,
        volume,
        skip,
        keep,
        deploy,
        whole_from,
        switch_from,
        action,
        reason,
    )
