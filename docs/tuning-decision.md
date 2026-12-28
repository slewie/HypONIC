# From measurements to a deployment decision

Run from the root of a source checkout with HypONIC's base dependencies.
The [example](../examples/tuning_decision.py) reads local data on CPU.
It never calls a model, starts a timing experiment or contacts a service.

```sh
python -m examples.tuning_decision ledger --requests 5 20 21
```

The [worked ledger](decision-ledger.md) has six search slots, five
evaluations and two independent checks. At five requests, skipping the
search costs 15 ms. After paying 32 ms, keeping A costs 47 ms in total
and deploying B costs 45 ms. Switching now saves 2 ms. The full procedure
loses 30 ms compared with skipping the search. Ties favor keeping A.

The first line per volume lists the alternatives. The second prices the
recommended action after payment. `net vs skip` compares that action with
never searching. `net vs keeping` compares it with keeping A after paying
for search and verification. For one request, keeping A costs 35 ms and
loses 32 ms against skipping. The unused 41 ms deployment is shown only
as an alternative.

For a structured result from existing trials, see
[pricing a fixed choice](payback.md). The same calculation powers the
serial comparisons here.

## Use your own observations

Copy [decision_ledger.csv](../examples/decision_ledger.csv) to `my-run.csv`.
Replace the rows, keep the header and supply your cap and one-time cost of
switching. All measurements must refer to the same serial workload and use
the same units. The example uses whole milliseconds and MiB.

```sh
python -m examples.tuning_decision ledger --file my-run.csv --cap 8 --switch-ms 0 --requests 10 100
```

1. **Measure.** Start with the existing configuration. For every search
   slot record a fresh ID, `search`, the setting name, status, latency,
   peak and cost. A failed call uses `failed` and empty readings. Include
   its actual cost. A `cached` slot repeats a previous successful reading
   at zero cost and adds no evidence. An identical delivery with the same
   ID counts once. IDs and setting names are exact strings. Empty values
   and leading or trailing whitespace are rejected to prevent accidental
   duplicate charges or split groups. Leave an unknown charge empty until
   reconciled.
2. **Select.** Among settings whose real calls all succeeded and stayed
   within the cap, take the lowest mean search latency. Ties keep the first
   setting observed. The same rule applies to keeping the baseline.
   A successful check cannot undo a failure or cap violation in search.
   If only the winner qualifies, report its cost without relative payback.
   The cap filters results after execution. It cannot
   protect the device during a trial.
3. **Check.** Freeze that choice. Append one fresh `check` per distinct
   baseline and winner on held-out requests. Record the full cost of
   verification even if it rejects the winner. Stop if no setting qualified.
   Checks never change the ranking. A missing charge or required check
   prevents a projection. Changing the cap can require different checks.
   The file covers one search. A check for a setting absent from that
   search stops pricing. Reconcile the source records before retrying.
   Replaying a different cap can leave previously checked settings outside
   the finalists. The report itemizes these additional checks and keeps
   their costs in the bill even if no setting qualifies. Use a single check
   when the baseline wins. Check the slot count against the executor's
   records since a missing row cannot be detected from the CSV alone.
4. **Price.** Pass several volumes in one command. The first strict saving
   uses unrounded totals. The whole search includes all confirmed costs,
   plus the switch fee on deployment. After payment only the switch fee
   remains avoidable. Include setup and measurement overhead once in the
   corresponding charges. A single check pair cannot establish reliability
   under changing load.

For an existing HypONIC search, replace the table lookup in
[`memory_budget.evaluate`](../examples/memory_budget.py) with a measurement
of one configuration. Adapt this wrapper to your own `measure` function.

```python
import hyponic as hp

def evaluate(params):
    latency_us, peak_mib, cost_ms = measure(params)
    return hp.Measurement(latency_us, cost_ms, constraints=(peak_mib,))
```

Use a space and initial point matching your workload. For fresh timings,
use `study.run(evaluate)` without the example's deterministic table cache.
Collect independent check readings for the two settings after selection.
Use the CSV route above if your values are in whole milliseconds, or
pass checks in microseconds and charges in milliseconds to the example's
`report` function. Never mix live search measurements with the archived
check table. Handle failed or interrupted calls using your executor's
[confirmed charges](finite-search.md) before pricing.

For direct calls, pass a nonempty sequence of positive request counts.
Use nonnegative Python or NumPy integers throughout. Check readings are
`(latency_us, peak_mib)` pairs. Round peaks up to whole MiB when recording
them. Use `None` for a failed check and still include its confirmed charge.
Missing payments, fractions, booleans and non-finite readings are rejected.
Zero means the charge was confirmed as zero. Pass `baseline_eligible=False`
to `report` if any real baseline call failed or exceeded the cap in search.
The default assumes the baseline passed the search screen.

## Replay the existing memory search

```sh
python -m examples.tuning_decision memory --cap 737
python -m examples.tuning_decision memory --cap 800 --requests 13522 13523 20000
```

The [SmolLM2 archive](../benchmarks/discrete/transfer.md) uses pass 0
for search and pass 1 for independent readings. As in the original
[walkthrough](finite-search.md#memory-budget-walkthrough), the offline
check is outside the bill. At 737 MiB ID 9 fits, but baseline 23 does
not. Relative payback is undefined. At 800 MiB both fit and ID 11 first
saves time at 13,523 requests.

To resume a paused search, use a fresh filename and the same cap. The
default run ID is shared by these commands. The last line reads the
finished run with no new evaluations.

```sh
python -m examples.memory_budget --memory 800 --journal decision.sqlite --pause-after 7
python -m examples.tuning_decision memory --cap 800 --journal decision.sqlite --requests 100
python -m examples.tuning_decision memory --cap 800 --journal decision.sqlite --requests 20000
```

To see the effect of reuse, start a different run in that same file.

```sh
python -m examples.tuning_decision memory --cap 800 --journal decision.sqlite --run-id reuse --requests 100
```

The bill covers the selected run ID, including charges before a pause.
The first line from SQLite counts new calls and cache hits on this invocation.
The run totals include restored hits too. With 20 cached readings the new
run pays zero for search and saves from request 1. The original run still
cost 62,797 ms. Repricing the same trials without cache gives a hypothetical
threshold of 13,523 requests. That cost is never added to the current bill.
Use the same run ID to resume, or a fresh file for a cold search.

## Compare search strategies on CPU retrieval

```sh
python -m examples.tuning_decision retrieval --requests 50 250 1000
python -m examples.tuning_decision retrieval --grid --requests 432 433
```

The [archived evaluation](../benchmarks/noisy/results.md) used 28 blocks,
three shared starts per block and ordinary selection. The example stores
sums of search time, held-out service time and counts of selected tile IDs.
It compares mean totals for baseline 14 and three 20-call strategies.
The search bill includes coordinator time. Independent validation is
outside the bill. Switching tile dimensions has no deployment fee.

On this host, keeping the baseline has the lowest mean total at 50
requests, local search at 250 and Optuna TPE at 1,000. The separate
`--grid` option permits 36 calls and one exhaustive path per block.
These projections change the volume while keeping the observed choices
fixed. They do not predict the best strategy on a new host.

## Run outside the checkout

Install the package from the same revision with `python -m pip install .`.
Copy `tuning_decision.py`, `payback.py`, `decision_ledger.csv` and `memory_budget.py` from
`examples/` into an `examples/` directory in an empty working directory.
Run the same module commands from its parent. The package does not ship
the example files. No benchmark dependencies are required.
