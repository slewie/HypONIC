# Should we pay for a search? Should we switch now?

This is a hand calculation for a small [synthetic ledger](../examples/decision_ledger.csv).
All times are in milliseconds. One request runs at a time. We already have
setting A. A switch costs 8 ms once, **only** if we deploy a different setting.
The cap of 8 MiB applies to selection. Trial 3 uses more memory than the cap.

## Count the work

The file is in receipt order. The first receipt for an ID confirms its
charge. A retry of that receipt must agree in every field. A new measurement
gets a new ID, even when it measures the same setting. An empty charge is
unresolved. A confirmed zero is different.

| Receipt | ID | Search slot | Setting | Work | Calls | Charge | Confirmed total |
|---:|---:|---:|---|---|---:|---:|---:|
| 1 | 1 | 1 | A | Baseline, 3 ms, 8 MiB | 1 | 6 | 6 |
| 2 | 2 | 2 | C | Failed after dispatch | 1 | 3 | 9 |
| 3 | 3 | 3 | D | 1 ms, 9 MiB, excluded | 1 | 4 | 13 |
| 4 | 4 | 4 | B | 1 ms, 7 MiB | 1 | 5 | 18 |
| 5 | 5 | 5 | A | Cached reading from slot 1 | 0 | 0 | 18 |
| 6 | 6 | 6 | B | Fresh repeat, 1 ms, 7 MiB | 1 | 4 | 22 |
| 7 | 6 | — | B | Same confirmation delivered twice | 0 | 0 | 22 |
| 8 | 7 | — | A | Independent check, 3 ms, 8 MiB | 1 | 4 | 26 |
| 9 | 8 | — | B | Independent check, 1 ms, 7 MiB | 1 | 6 | 32 |

The search spends **six slots, five calls and 22 ms**. A six-slot limit
allows the repeat. A 21 ms search budget would rule out that 4 ms repeat
after spending 18 ms. Never discard an actual overrun to make a run fit.

Freeze B before reading the two checks. They add **two calls and 10 ms**
outside the search budget. Both checks are paid even if we keep A.
Only the check latencies enter the projections below.

## Compare the options

| Total elapsed time | 4 requests | 5 | 20 | 21 |
|---|---:|---:|---:|---:|
| Keep A from the start, 3 ms each | 12 | 15 | 60 | 63 |
| Search, check and keep A, 32 ms plus 3 ms each | 44 | 47 | 92 | 95 |
| Search, check and deploy B, 40 ms plus 1 ms each | 44 | 45 | 60 | 61 |

**Before paying**, the whole procedure recovers 40 ms at 20 requests.
The first strict saving is 2 ms at 21. **After paying** the 32 ms, only
the 8 ms switch remains avoidable. Four requests tie and five justify
switching. At five requests switching now saves 2 ms over keeping A now,
even though the whole procedure loses 30 ms against skipping the search.
Keep A on ties. These are projections from a single pair of checks.

## Change one assumption at a time

| Change | Expected outcome |
|---|---|
| B takes 3 ms or 4 ms in the check | Equal or slower service. Keep A. No positive volume pays back the switch. |
| Switch cost is zero | After payment B saves time from request 1. The full procedure ties at 16 and saves from 17. |
| Cap is 7 MiB | A is inadmissible. B passes. Report its cost and feasibility without a relative payback. |
| Cap is 6 MiB, or all measurements fail | No feasible search winner. Stop before buying checks. Preserve all search charges. |
| B exceeds the cap on the check only | Reject B. If A still fits, keeping A costs 32 ms plus service. |
| ID 8 has no confirmed charge | 26 ms confirmed. Keep the outstanding reservation open and withhold the total and the decision until reconciliation. |
| Receipt 7 changes the charge for ID 6 | Reject the conflicting confirmation. Removing the identical receipt has no effect. |

The ledger is a teaching example. Its IDs cover both stages. A live search
must reserve costs before dispatch and reconcile unsettled IDs with the
executor. See [finite search and recovery](finite-search.md).
