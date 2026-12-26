# Fresh evaluation log

The [collection code](../run.py) and [protocol](../protocol.json) were frozen
at repository revision `4002b83`. This was a single run. All 28 search workers
finished before any of the 28 held-out workers ran. The [search lock](frozen.json)
covers the entire [search record](search.jsonl). Each [validation block](validation.jsonl)
references its digest. The [manifest](manifest.json) records both file hashes
and elapsed times. Read the [ledger schema](../README.md#reproduce-the-comparison)
before comparing counts.

| Stage | Inputs | Workload calls | Wall time |
|---|---|---:|---:|
| Search | 2000 to 2054, even | 2,016 first and repeat + 84 probes | 40.83 s |
| Validation | 2001 to 2055, odd | 5,040 checks + 168 probes | 41.49 s |

The 82.32 s total includes startup and coordination. The 7,308 serial
measurements used 13.73 s of evaluator work. No missing blocks, failed
results or timeouts. All 56 workers recorded the same environment and one
BLAS thread. All input hashes differ. The individual paths share physical
calls, so their standalone costs cannot be added to recover collection time.

## Controls and deviations

The initial baseline probe was systematically slower than the later probes,
despite a warm-up. Search probe medians in order were 2.001, 1.857 and
1.850 ms. The first and last validation medians were 2.002 and 1.852 ms.
Sweeps were shuffled. A repeat is always in the later sweep, so residual
order effects can still favor repeats. No probe entered a shortlist.

The calibration gap of 17.6634% was held fixed. On the 28 fresh panels
the 75th percentile of first vs second discrepancies for feasible tiles
was only 2.39%. All 252 adaptive decisions bought repeats. The experiment
therefore cannot resolve whether switching between exploration and
confirmation helps. No threshold was refitted and no block was discarded.

| Local, ordinary vs adaptive | Development | Evaluation |
|---|---:|---:|
| Held-out feasible for both | 6/6 | 84/84 |
| Within 5% of optimum for both | 4/6 | 57/84 |
| Median first hit among hits, both policies | 10.77 ms | 12.47 ms |
| Paired benefit in baseline units | +0.264% | +0.144% |
| Range after dropping one block | +0.094 to +0.435% | +0.102 to +0.171% |

The full ordinary TPE paths contained 545 replaced proposals across
1,680 charged calls. For example, in block 0, seed 17, trial 5 evaluated ID 30.
The next proposal repeated 30. Trial 6 failed before dispatch and trial 7
evaluated ID 35. The cost of the rejection is in coordinator time.
