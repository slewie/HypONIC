# M17 v1 · How many retrieval trials should we buy?

Retrospective replay of [M9](../noisy/README.md) at bf51c68. Even evaluation
summaries were seen before design. Fit only on development (2 blocks).
The [settings](protocol.json) and [input hashes](inputs.json) precede comparisons.
A request is one warm CPU retrieval (all 96 queries). The measured 512 KiB
cap covers only the temporary score matrix. This experiment permits soft
violations. No monetary prices are available.

## Audit and scope

Check LF-normalized SHA-256, M9 read_series locks, schedules, paths, validation
and complete pairs. Stop on corruption, missing prices or invalid validated
baseline. Match ordinary IDs, bills and scores against M9 evaluate at 1,000
requests for calls and the retrospective 55 ms affordable prefix (whole pairs,
no in-flight work). Expect 84 paths per method and 28 grid rows per mode.
Both archives passed full input and proposal regeneration with the reviewed
M9 replay source e441ed3e… at d043290. Current library sources differ.
To repeat this additional audit in a clean temporary directory, extract
`git archive d043290 benchmarks hyponic` there and run from that directory
using the project environment for each series S (development, evaluation):

```sh
python -m benchmarks.noisy.analysis S benchmarks/noisy/S --audit
```

Replay environment matches archived Python 3.13.13, NumPy 2.5.5 and Optuna
5.1.0 on Windows AMD64. M9 recorded OpenBLAS 0.3.34.237.2, one thread.
The normal replay checks journals without regenerating proposals.

Separate arithmetic control from [SmolLM2](../../examples/memory_budget.py),
800 MiB, seed 42. ID 11 saves 5000 × (134.625 − 129.981) ms = 23.220 s
against ID 23. Subtract 14.520 or 62.797 s for 5 or 20 calls to get +8.700
or −39.577 s. Only one check pair, no confirmation charge. Exclude the
737 MiB case with an infeasible default.

## Paid information and calibration

Use M9 ordinary only. Ledger.bill prices complete pairs up to 20 with
replay's decision cost only in pair ten. Zero keeps ID 14 for free.
The first pair buys the baseline. Grid buys 36 once per block. Count
errors and over-cap calls even when all fail. For example, two failed
calls of 2 and 3 ms plus 1 ms coordination lose 6 ms on fallback. Reject
duplicate payments and unresolved attempts. Rank usable calls by latency
then ID. No repeats in ordinary. Validate the selected ID by the median
of five separate check latencies, requiring five usable results. Missing
winner or failed validation retains baseline with all costs, no runner-up.

Minimize mean total / keep on development with equal starts, volumes and
blocks. F chooses one budget per method, V one per method and planned N.
Strong chooses among keep, the three V and grid per N. Break ties by
smaller budget then listed order. For V > 4 calibrate the median of the
six search winner/base latency ratios at V, skipping invalid pairs.
A buys four and stops if the current ratio is at most that median.
Missing ratio or threshold continues. Otherwise V ≤ 4 passes through.
Freeze settings before evaluation and hash decisions (including winner)
before evaluation scoring. Compare hindsight minima on the same path
over all budgets and separately over {4,V} when eligible ({V} otherwise).

## Cost and decision

Integer ns. Keep = actual requests × validated baseline. Total = paid
worker + coordinator + extra decision + confirmation + switch + actual
requests × validated served latency. Shared setup, warm-up, controls and
research validation are outside the decision. Assume available history,
zero additional M17 overhead and free loop-bound switch in primary.
Also price the first one or all five check **work** durations in ledger
order for a new winner, even on failure. These are cost proxies only.
One check cannot reproduce five-check validation. Vary actual volume
separately without retraining or changing choices. For a uniform extra
charge on the challenger per decision the break-even ns is mean paired
gain divided by mean reciprocal reference total. Compare with amortized
development wall time if the history must be bought.

Gain = 1 − total / keep. Paired gain uses the reference total instead.
Average ratios over starts within block and N, then equally over N and
28 blocks. Grid and keep are shared references. Report median and
leave-one-out range of block effects, worst individual loss and changes.
Use NumPy default_rng percentile bootstrap of whole blocks. Intervals
are descriptive on consecutive processes on one host with reused seeds.
Only recommend fresh A testing if Local A/V averages ≥5%, A beats strong,
every leave-one-out mean is positive, confirmation failures do not increase
and both eligible branches occur. V/F is secondary. Assess V separately
against keep and strong. No transfer or API decision follows automatically.

## Reproduce

From the repository root with the project's test dependencies installed,
run the following offline commands. On Windows substitute
`.venv\Scripts\python.exe` for `python`. The pilot regenerates the lock in
a temporary directory and compares it with the committed files before
writing summaries. The policy module alone rebuilds the committed lock,
so omit it for verification.

```sh
python -m benchmarks.budget.archive
python -m benchmarks.budget.pilot
python -m benchmarks.budget.verify
python -m pytest -q tests/test_search_budget.py
```

[Results and recommendations](RESULTS.md) · [All winners](winners.csv) ·
[SHA-256 lock](lock.json). Empty winner means no selection. In choices.csv,
N=0 marks the single volume-independent grid choice per block. In costs.csv,
time means the 55 ms cut, factor scales actual requests, checks prices
confirmation calls, and losses count totals above keep. In contrasts.csv,
X/Y reports the gain of X relative to Y, worst is the smallest gain and
margin_ns is signed break-even overhead. Counts across volumes reuse paths.

### Grid deadline supplement (review, 2026-12-30)

The original 362c255 lock recorded Grid at 36 calls. The retrospective
[55 ms grid choices](grid_time.csv) add the paid call count and winning
ID for every block. A [separate checksum](grid_lock.json) binds them to
the unchanged original lock. The pilot checks both before scoring.
Use the policy module to regenerate both sets of files. The independent
verifier sums the raw grid pairs up to the deadline and checks both fields.

### Additional analyses after review (2026-12-30)

The pilot and verifier commands above also generate and independently
check these retrospective analyses. All use the original primary cost
scenario and leave the v1 criteria and selected policies intact.

* [History](history.json) compares the whole development wall clock with
  the margin on mean paired percentages and with mean time saved. The
  first strictly profitable count uses exact fractions before rounding.
* [Equal calls](equal_calls.csv) holds the block, seed, N and trial count
  fixed. The reference is Local, with worker and coordinator time included.
* [Launch decisions](launch.csv) separate starting a search from sizing it.
  The [single positive budget](skip.json) reuses the N values where V
  starts. Within each method, minimize mean total / keep on development
  over those volumes and budgets 2, 4, …, 20, breaking ties toward fewer
  calls. Skip all other volumes. A blank conditional mean indicates no
  launches. V_gain uses the simpler policy as reference and saved_ns
  averages its total minus V's total over all decisions in the row.

The verifier requires canonical v1 scenario keys, including factor 1
written as 1, and independently checks primary.json against raw blocks.
All seven CSV files must use the exact column names and order in
[HEADERS](verify.py). The verifier rejects duplicate headings and rows
with missing or extra cells before mapping values to names. Preserve
empty cells such as a missing winner when exporting a table.
