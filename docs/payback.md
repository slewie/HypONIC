# Pricing a fixed choice

The same two decisions arise in the [small ledger](decision-ledger.md)
and in recorded searches. Before tuning, compare the cost of running the
baseline with the entire procedure. Once the trials have been paid for,
compare keeping the baseline with switching. The cost already incurred
still appears in both totals.

| Input | [Memory limit](tuning-decision.md#replay-the-existing-memory-search) | [Concurrent serving](../benchmarks/llama_cpp/payback/data/results.md) |
| --- | --- | --- |
| Frozen choice | Baseline 23 and pick 11 at 800 MiB | Default 23 and local pick 11 |
| One unit of work | One serial request | One restart window of 3,200 orders |
| Search charge | 62,797 ms for 20 uncached evaluations | Elapsed time of the eight-call path |
| Service measurement | Independent pass, 134,625 vs 129,981 µs | Start, warm-up, 100 concurrent waves and shutdown |
| Constraints | Search and check must fit the cap | Eligibility on recorded blocks |
| Switch rule | Strict saving, zero fee | Both controls must pass the effect and stability rule |

At 737 MiB the original setting is inadmissible. The cost of the new
setting is still useful, but a relative saving against that baseline
is undefined. In the serving comparison the cheaper projection can fail
the switch rule. Both examples exclude shared offline verification from
their standalone search bills. Include checks purchased for a deployment
decision, as in the small ledger.

## Data boundary

Freeze the settings before examining independent checks. Keep feasibility,
measurement, and the decision to allow a switch outside the cost calculation.
A score used for selection cannot establish a price or a fresh service rate.

| Source | Search receipts | Facts supplied separately |
| --- | --- | --- |
| Manual | One ID for each attempt, stage, status, confirmed charge and unit | Independent rates, feasibility, switch fee and volume |
| HypONIC | Trial IDs, states and recorded costs from one study | Cost unit and confirmation of ambiguous zero charges |
| Optuna export | Trial numbers, states and executor metadata | Dispatch and billing records if absent from the export |

The input pattern is `account(receipts, unit="ms", switch=8)`. Use manual
receipts directly or convert search records with `study_receipts(study, ...)`
or `optuna_receipts(rows)`, then include separately paid checks.

All three paths use the same calculation. For example, for 22 ms of search,
10 ms of checks, an 8 ms deployment fee and rates of 3 and 1 ms per request,
five requests cost **15 ms** if search is skipped, **47 ms** if the old
setting is kept after tuning and **45 ms** if the choice is deployed.
The first strict savings are at 21 requests for the whole procedure and
5 for switching after payment.

Use integer costs in a common unit. A service rate is the cost of one
complete work unit. A linear projection assumes a fixed one-time cost
and constant rate. Price each batch size, tariff or restart schedule
separately. For overlapping workers use the measured elapsed search
interval. Summing worker times double-counts overlap.

A hand calculation requires deduplicating receipts, checking unresolved
charges and recomputing three totals and two thresholds for each scenario.
A reusable example can carry those steps across sources. It cannot infer
which charges were shared, reconstruct missing measurements, select an
optimizer or determine whether the evidence is sufficient to deploy.


## Receipt rules

Use one ledger per decision and globally unique string IDs within it.
A new attempt has a new ID, even for the same setting. An identical
confirmation counts once. A changed stage, cost or status under the
same ID is a conflict. Reconcile pending work and missing prices with
the executor before calling `account`. A reservation is an upper bound.

- Record actual costs for completed, failed, timed-out, pruned and
  cancelled work. Use `unsent` for cancellation before dispatch and
  `cached` for reuse. Both consume a search slot with zero new charge.
- Include each charge incurred by tuning under `search`, `calibration`
  or `check`. The latter two stages are sequential here. Costs incurred
  even if tuning is skipped are outside this comparison. The switch
  quote is a separate argument in the ledger unit.
- For a parallel search with recorded trial durations, pass
  `parallel=True, search_elapsed=...` in the same unit. This interval
  covers coordination and all workers. The other stages must lie
  outside it. Use ordinary addition for separately billed worker time.
- A `Check` carries a held-out rate and the combined eligibility verdict
  from search and verification. Use `Check(None, "ms", eligible=False)`
  for a failed check. Missing checks on eligible finalists must be
  collected before pricing. Cached search values provide no fresh evidence.


## Read a projection

The [calculation](../examples/payback.py) takes explicit bills or itemized
receipts. If the totals are already verified, use this form from the
repository root.

```python
from examples.payback import Bill, Check, project

bill = Bill(unit="ms", search=22, check=10, switch=8)
a, b = Check(3, "ms"), Check(1, "ms")
row = project(bill, a, b, 5)
assert (row.skip, row.keep, row.deploy) == (15, 47, 45)
assert (row.action, row.chosen) == ("switch", 45)
assert (row.whole_from, row.switch_from) == (21, 5)
```

For positive per-unit gain `g`, the first strict saving is
`(bill.paid + bill.switch) // g + 1` for the whole procedure and
`bill.switch // g + 1` after payment. Equality favors keeping the original.
If the alternative costs as much or more per unit, both thresholds are
`None`. Use `row.reason` to distinguish that case from a failed check.

Pass `None` for an absent baseline or when there is no distinct alternative.
An ineligible option has no projected total. Without an eligible baseline
the result still prices an eligible alternative but gives no relative
threshold or recommendation. With two eligible options, `allow_switch=False`
keeps the original setting even when deployment looks cheaper. The reported
thresholds describe costs alone. The field `chosen` includes the paid bill
and applies the switch rule.
