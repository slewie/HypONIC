# Pricing a fixed choice

Run `python -m examples.payback_inputs` from the repository root to
[try a recorded search](#convert-an-existing-search). For verified totals
only, start with [a single projection](#read-a-projection).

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

Use integer costs in a common unit. Convert durations to that unit before
passing their integer counts. A service rate is the cost of one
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
the executor before calling `account`.

A reservation tracks budget held for outstanding work. With a soft limit
and no `cost_bound`, a trial can reserve zero and still incur a charge.
With a declared bound, the journal reserves that amount but records the
full confirmed charge even if it exceeds the bound. For example, a trial
that costs 5 units counts as 5 whether it reserved 0 or 1. Never add
the reservation to the final bill or use it to price an unknown result.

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

## Convert an existing search

Run `python -m examples.payback_inputs` from the repository root.
The [example](../examples/payback_inputs.py) uses a small in-memory
export. It counts two successful calls, an unsent proposal and a paid
failure. Search costs 14 ms and the two checks cost 10 ms. With the
same service rates and fee as above, the whole procedure saves time
from request 17. This example uses only the Python standard library.

Use one complete run at a time. Here are the equivalent manual receipts.

```python
from examples.payback import Check, Receipt, account, project

search = [
    Receipt("trial-0", "search", "completed", 6, "ms"),
    Receipt("trial-1", "search", "unsent", 0, "ms"),
    Receipt("trial-2", "search", "failed", 3, "ms"),
    Receipt("trial-3", "search", "completed", 5, "ms"),
]
checks = [
    Receipt("check-A", "check", "completed", 4, "ms"),
    Receipt("check-B", "check", "completed", 6, "ms"),
]
bill = account(search + checks, unit="ms", switch=8)
assert project(bill, Check(3, "ms"), Check(1, "ms"), 17).chosen == 49
```

Replace only `search` when the same trials are stored elsewhere.

- For an existing HypONIC study, use
  `from examples.payback_inputs import study_receipts` and
  `search = study_receipts(study, unit="ms")`. Check the recorded unit
  against the executor. A trial with an omitted charge can have cost zero.
  Use `zero_ids=[2]` only when the executor confirms that evaluation 2
  was free. Use `unsent_ids=[1]` only when the executor confirms that
  trial 1 never left the queue. A rejected reply can leave a dispatched
  trial marked cancelled with `evaluated=False`. If work was billed,
  supply corrected manual receipts. Cache hits need no confirmation.
- For a closed HypONIC journal in the existing SQLite format, use
  `journal_receipts(path, "default", unit="ms")` from the same module.
  Supply the exact string run ID. For example, `"01"` and `"1"` identify
  different runs. The same confirmation arguments apply. The reader
  requires a matching run and a status, evaluation flag, cost and
  reservation for every trial. It opens the file in read-only mode.
  Neither path finishes a partial run. Verify the slot count and
  resolve outstanding reservations first.
- For Optuna, export recorded metadata in the environment where the study
  lives. The executor must have recorded integer `cost`, string `unit`
  and boolean `dispatched` in each trial's user attributes. For `FAIL`
  or `PRUNED` before dispatch, record `dispatched=False` and zero cost.
  After dispatch, record `dispatched=True` and the confirmed cost, even
  when a trial fails or stops early. A `COMPLETE` trial requires dispatch.
  An objective score or trial duration cannot establish these facts.

```python
import json
from pathlib import Path

rows = [
    dict(
        number=t.number,
        state=t.state.name,
        user_attrs={k: t.user_attrs.get(k) for k in ("cost", "unit", "dispatched")},
    )
    for t in study.get_trials()
]
Path("trials.json").write_text(json.dumps(rows), encoding="utf-8")
```

Read this export without importing Optuna.

```python
import json
from pathlib import Path
from examples.payback_inputs import optuna_receipts

search = optuna_receipts(json.loads(Path("trials.json").read_text(encoding="utf-8")))
```

The three converters expect trial numbers starting at zero with no gaps.
Identical Optuna confirmations count once, even if the rows arrive out
of order. A conflicting confirmation stops the calculation. Pass
`expected_trials=4` for the four-slot example when the executor confirms
that count. Include cached and unsent slots. Use the actual number issued,
which can be smaller than the budget. A missing tail cannot be detected
without this independent count. Manual receipt IDs can be arbitrary strings.

Include separately measured coordination cost once under a fresh search
ID for serial billing. If pricing a parallel interval, use the measured
elapsed time instead.

## Checks against recorded workloads

[Regression tests](../tests/test_payback_archives.py) reconstruct the
following costs from the archived runs. The selected configurations and
the host are fixed. Varying the projected volume does not measure new
performance.

| Workload | Included in the comparison | Result |
| --- | --- | --- |
| [SmolLM2](../benchmarks/discrete/transfer.md) | 20 recorded search calls, offline checks excluded | At 800 MiB, 62,797 ms of search saves 4.644 ms per request. The first strict saving is at 13,523 requests. |
| [CPU retrieval](../benchmarks/noisy/results.md) | Evaluation work and coordinator time. Independent checks excluded | At 20 calls, the lowest mean total changes from baseline to local at 81 requests and to TPE at 568. With a separate 36-call budget, grid takes over at 433. |
| [Concurrent orders](../benchmarks/llama_cpp/payback/data/results.md) | Setup, coordination, eight launches and their journal time. Shared calibration and acceptance excluded | Over ten windows, skipping costs 1,541.60 s on average. Deploying the local pick would cost 1,483.92 s. Keeping the original after search costs 1,578.54 s. |

In retrieval, each method has three starts in each of 28 blocks, except
for the single grid path and the baseline. The median individual threshold
for local search is **74**. To find the cheapest method at a fixed volume,
average the totals for each method at that volume. This gives **81** for
the first change. The two statistics answer different questions.

In concurrent serving, keep all six paired blocks. The strict thresholds
in restart windows are shown below. The archived report counts equality
as recovery. The strict calculation here gives the same finite thresholds
on these observations.

| Reference | Block 0 | 1 | 2 | 3 | 4 | 5 | Losses at 10 windows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary | Never | 20 | 4 | 4 | 3 | 3 | 2/6 |
| Control | Never | 3 | 3 | 12 | 11 | 3 | 3/6 |

The mean paired savings are 3.60% and 2.76%. Both miss the recorded
minimum of about 8.10%. The rule also requires positive savings in every
block and a mean above that minimum after omitting any one block.
Both references must pass all three checks. Use their joint result
for `allow_switch` in every block. Here it is `False`. The 36.947 s spent searching
remains in the price of keeping the original.

Setting the search price to zero while keeping every other observation
fixed raises the means to 6.00% and 5.18%. That change describes a
different cost assumption. It gives no estimate of timing uncertainty.
The six blocks reuse one selected configuration.

## Run outside the repository

These are source examples. The package exports and the journal schema
are unchanged. From the checkout, install the matching revision with
`python -m pip install .` for the Study example. Copy
[`payback.py`](../examples/payback.py) and
[`payback_inputs.py`](../examples/payback_inputs.py) to an `examples`
directory in a separate working directory. From its parent run
`python -m examples.payback_inputs`. The last line should report
`17 requests | paid 24 ms | switch | total 49 ms | net vs skip 2 ms`.
The manual and exported records need no installed optimizer.

To check the Study path with one already recorded measurement, run this
in the same directory. The value 100 is a selection score. The charge
is 6 ms. Changing the horizon reuses the same bill and checks.

```python
import hyponic as hp
from examples.payback import Check, account, project
from examples.payback_inputs import study_receipts

study = hp.Study({"size": [1]}, method="random", max_evals=1)
trial, = study.ask()
study.tell(trial.id, 100, cost=6)
bill = account(study_receipts(study, unit="ms"), unit="ms", switch=0)
a, b = Check(3, "ms"), Check(1, "ms")  # Offline checks excluded from billing.
tie = project(bill, a, b, 3)
assert tie.skip == tie.deploy
assert project(bill, a, b, 4).whole_from == 4
```
