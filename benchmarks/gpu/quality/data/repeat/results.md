# Time to a routing target

Repeat with new seeds and a tensor offset. Matched GPU replays are separate.

NVIDIA GeForce RTX 4060 Laptop GPU and AMD Ryzen 7 7735HS with Radeon Graphics. All times are in ms.
ARC uses 306 validation questions (target 857). Pool includes ARC
and uses 4,915 (target 28,935). Lower loss is better within a panel.
Every search runs for 5,157 candidates, including the 37-point tail.

![Fraction reaching the target by host delivery time](attainment.svg)

Timely means the first qualifying checkpoint arrived by 50 ms. Late
counts first hits after that deadline. All remaining runs missed the
target entirely. Capped time is the mean over **all** runs, charging
50 ms for both kinds of miss. Full is median total elapsed time.
Peak is the maximum tracked allocation in MiB.

| Panel | Phase | Method | Timely | Late | Capped | Full | Peak |
|---|---|---|---:|---:|---:|---:|---:|
| arc | first | numpy | 0/2 | 0 | 50.00 | 13.88 | 0.83 |
| arc | first | eager | 0/2 | 1 | 50.00 | 300.46 | 8.90 |
| arc | first | compiled | 0/2 | 1 | 50.00 | 10149.81 | 32.30 |
| arc | warm | numpy | 2/12 | 0 | 42.13 | 4.78 | 0.83 |
| arc | warm | eager | 8/12 | 0 | 29.41 | 34.74 | 8.90 |
| arc | warm | compiled | 7/12 | 0 | 25.59 | 15.95 | 8.90 |
| pool | first | numpy | 1/2 | 0 | 32.52 | 47.24 | 10.43 |
| pool | first | eager | 0/2 | 1 | 50.00 | 278.30 | 18.50 |
| pool | first | compiled | 0/2 | 2 | 50.00 | 10985.41 | 32.90 |
| pool | warm | numpy | 2/12 | 0 | 45.32 | 33.35 | 10.43 |
| pool | warm | eager | 5/12 | 0 | 38.13 | 43.86 | 18.50 |
| pool | warm | compiled | 7/12 | 0 | 28.12 | 24.66 | 18.53 |

## Equal-budget quality

Mean total loss at the end of each run, including misses. The last
column scores only timely first hits on test. It is conditional on
success and unavailable when none arrived. Test counts are 314 for
ARC and 4,887 for pool. The scoring rule charges 20 per error and
three per escalation. No test outcome enters optimization.

| Panel | Phase | Method | Validation | Test | Test at timely hit |
|---|---|---|---:|---:|---:|
| arc | first | numpy | 866.0 | 1159.0 | — |
| arc | first | eager | 869.5 | 1137.0 | — |
| arc | first | compiled | 857.5 | 1162.5 | — |
| arc | warm | numpy | 864.5 | 1144.8 | 1124.0 |
| arc | warm | eager | 863.8 | 1144.6 | 1146.5 |
| arc | warm | compiled | 862.2 | 1148.3 | 1142.3 |
| pool | first | numpy | 28994.0 | 29987.5 | 29963.0 |
| pool | first | eager | 28928.0 | 29827.5 | — |
| pool | first | compiled | 28913.0 | 29828.5 | — |
| pool | warm | numpy | 28980.2 | 29861.8 | 29839.0 |
| pool | warm | eager | 28956.3 | 29887.8 | 29889.2 |
| pool | warm | compiled | 28923.3 | 29845.3 | 29841.9 |

* arc test loss was 1,106 for uniform weights and 1,230 for the validation-selected single model.
* pool test loss was 29,994 for uniform weights and 30,037 for the validation-selected single model.

## Session sensitivity and startup

Compiler sums Inductor backend calls inside first use. Full first use
also includes tracing, dispatch, transfers and execution. Adjusted
adds positive first-use excess over the warm median divided by 1,000
to warm capped time. It can exceed 50 ms. All warm columns use six
searches per session. Test is mean final test loss.

| Panel | Session | Method | First | Compiler | Warm full | Timely | Capped | Adjusted | Test |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| arc | 0 | numpy | 12.63 | 0.00 | 5.00 | 2/6 | 34.26 | 34.26 | 1136.5 |
| arc | 0 | eager | 248.57 | 0.00 | 36.70 | 3/6 | 31.19 | 31.40 | 1133.7 |
| arc | 0 | compiled | 9435.66 | 6281.85 | 14.37 | 4/6 | 21.73 | 31.15 | 1144.2 |
| arc | 1 | numpy | 15.13 | 0.00 | 4.78 | 0/6 | 50.00 | 50.01 | 1153.0 |
| arc | 1 | eager | 352.36 | 0.00 | 33.04 | 5/6 | 27.62 | 27.94 | 1155.5 |
| arc | 1 | compiled | 10863.95 | 7142.40 | 16.98 | 3/6 | 29.45 | 40.30 | 1152.5 |
| pool | 0 | numpy | 33.29 | 0.00 | 31.08 | 0/6 | 50.00 | 50.00 | 29863.2 |
| pool | 0 | eager | 277.33 | 0.00 | 44.50 | 2/6 | 40.34 | 40.57 | 29888.5 |
| pool | 0 | compiled | 9299.40 | 6164.54 | 18.85 | 4/6 | 24.08 | 33.36 | 29874.5 |
| pool | 1 | numpy | 61.20 | 0.00 | 34.40 | 2/6 | 40.64 | 40.67 | 29860.3 |
| pool | 1 | eager | 279.26 | 0.00 | 43.74 | 3/6 | 35.93 | 36.16 | 29887.0 |
| pool | 1 | compiled | 12671.42 | 8539.99 | 26.82 | 3/6 | 32.16 | 44.81 | 29816.2 |

### When does compilation pay for itself?

For N full searches, charge N times the estimated warm duration
plus positive first-use excess over that duration. Subtract the
alternative's own startup when comparing costs. Compiler callbacks
are already included. Compare against the faster warm alternative
under each estimator. Round up to the first whole search at parity.
A dash means no steady saving. This assumes one reusable set of
graphs and stable runtimes. It ignores target attainment.

The original projection uses medians. Means estimate cumulative
cost including slower runs. Savings in seconds at 1,000 full searches
favor compiled when positive. Ranges omit one warm block at a time
and keep the same cold observations. Each session has just one
first use per method. These scenarios carry no confidence bounds.

| Panel | Session | Warm estimate | Alternative | Searches to parity | Saved at 1,000 (s) | Omit one block (s) |
|---|---:|---|---|---:|---:|---:|
| arc | 0 | median | numpy | — | -18.779 | -19.470 to -18.088 |
| arc | 0 | mean | numpy | — | -18.933 | -19.281 to -18.708 |
| arc | 1 | median | numpy | — | -23.039 | -23.625 to -22.453 |
| arc | 1 | mean | numpy | — | -22.885 | -23.130 to -22.666 |
| pool | 0 | median | numpy | 759 | +2.952 | +1.806 to +4.097 |
| pool | 0 | mean | numpy | 829 | +1.918 | +0.863 to +3.215 |
| pool | 1 | median | numpy | 1665 | -5.036 | -6.313 to -3.759 |
| pool | 1 | mean | numpy | 1678 | -5.097 | -5.901 to -4.186 |

## What drove the deadline result?

Warm runs only. Reached counts every hit within the evaluation budget.
Penalty is the contribution of misses and late hits to the capped mean
in ms. The range shows adjusted time saved versus NumPy after dropping
each warm block in turn, including its NumPy run. The cold triplet stays.
These are sensitivity checks, without confidence bounds.

| Panel | Session | Method | Reached | Late | Timely | Penalty | Savings range |
|---|---:|---|---:|---:|---:|---:|---|
| arc | 0 | numpy | 2/6 | 0 | 2 | 33.33 | — |
| arc | 0 | eager | 3/6 | 0 | 3 | 25.00 | -9.6% to +12.1% |
| arc | 0 | compiled | 4/6 | 0 | 4 | 16.67 | -10.6% to +37.4% |
| arc | 1 | numpy | 0/6 | 0 | 0 | 50.00 | — |
| arc | 1 | eager | 5/6 | 0 | 5 | 8.33 | +38.1% to +53.1% |
| arc | 1 | compiled | 3/6 | 0 | 3 | 25.00 | +10.9% to +27.6% |
| pool | 0 | numpy | 0/6 | 0 | 0 | 50.00 | — |
| pool | 0 | eager | 2/6 | 0 | 2 | 33.33 | +10.1% to +22.7% |
| pool | 0 | compiled | 4/6 | 0 | 4 | 16.67 | +26.6% to +43.7% |
| pool | 1 | numpy | 2/6 | 0 | 2 | 33.33 | — |
| pool | 1 | eager | 3/6 | 0 | 3 | 25.00 | -3.1% to +23.3% |
| pool | 1 | compiled | 3/6 | 0 | 3 | 25.00 | -24.8% to +5.2% |

### Matched GPU replays

Both GPU methods replay every native warm CUDA seed in alternating
order after the main series. Their checkpoint losses must match the
original path. These rows reuse the same seeds and are excluded from
all primary estimates. The independent CPU generator is checked using
a common random tape in the numerical pass.

| Panel | Session | Method | Reached | Timely | Capped ms | Full median ms |
|---|---:|---|---:|---:|---:|---:|
| arc | 0 | eager | 7/12 | 7 | 28.31 | 27.82 |
| arc | 0 | compiled | 7/12 | 7 | 24.46 | 13.16 |
| arc | 1 | eager | 8/12 | 8 | 30.35 | 36.58 |
| arc | 1 | compiled | 8/12 | 8 | 22.85 | 15.43 |
| pool | 0 | eager | 6/12 | 6 | 33.29 | 34.59 |
| pool | 0 | compiled | 6/12 | 6 | 29.59 | 18.41 |
| pool | 1 | eager | 6/12 | 6 | 33.63 | 36.37 |
| pool | 1 | compiled | 6/12 | 6 | 30.19 | 20.91 |

Full-run comparisons use the same CUDA seed within each pair.
The medians below pool the two sessions for each panel.

| Panel | Compiled faster | Eager median ms | Compiled median ms |
|---|---:|---:|---:|
| arc | 24/24 | 32.41 | 13.91 |
| pool | 24/24 | 35.79 | 19.39 |

## Within-block differences

GPU minus NumPy in ms. Positive means CPU was faster. Block zero
is first use. Each pair of columns gives complete and capped time.
Orders use N for NumPy, E for eager and C for compiled. Each seed
has its own path. Difficulty can vary within a block.

| Panel | Session | Block | Order | E full | E capped | C full | C capped |
|---|---:|---:|---|---:|---:|---:|---:|
| arc | 0 | 0 | NCE | +235.94 | +0.00 | +9423.03 | +0.00 |
| arc | 0 | 1 | CEN | +21.23 | +7.15 | +7.78 | +1.25 |
| arc | 0 | 2 | ENC | +33.89 | +0.00 | +10.64 | -38.71 |
| arc | 0 | 3 | CNE | +34.01 | +0.00 | +9.85 | -41.16 |
| arc | 0 | 4 | ECN | +32.69 | -32.37 | +8.96 | +0.00 |
| arc | 0 | 5 | NEC | +28.68 | +6.83 | +10.58 | +48.05 |
| arc | 0 | 6 | NCE | +32.25 | +0.00 | +9.30 | -44.58 |
| arc | 1 | 0 | ENC | +337.22 | +0.00 | +10848.82 | +0.00 |
| arc | 1 | 1 | NCE | +31.35 | -27.19 | +11.84 | -41.75 |
| arc | 1 | 2 | CNE | +25.87 | -37.45 | +11.99 | -40.47 |
| arc | 1 | 3 | NEC | +26.08 | -32.76 | +10.82 | +0.00 |
| arc | 1 | 4 | ECN | +28.25 | +0.00 | +13.14 | -41.06 |
| arc | 1 | 5 | CEN | +28.02 | -21.30 | +12.88 | +0.00 |
| arc | 1 | 6 | ENC | +31.04 | -15.59 | +11.62 | +0.00 |
| pool | 0 | 0 | CNE | +244.05 | +34.96 | +9266.12 | +34.96 |
| pool | 0 | 1 | NEC | +35.29 | +0.00 | -15.51 | +0.00 |
| pool | 0 | 2 | NCE | +16.05 | -26.29 | -4.70 | -40.78 |
| pool | 0 | 3 | CEN | +6.12 | +0.00 | -10.24 | -42.68 |
| pool | 0 | 4 | ENC | +13.32 | +0.00 | -7.02 | -30.15 |
| pool | 0 | 5 | CNE | +8.81 | +0.00 | -16.47 | +0.00 |
| pool | 0 | 6 | ECN | +8.08 | -31.66 | -13.23 | -41.90 |
| pool | 1 | 0 | NCE | +218.06 | +0.00 | +12610.23 | +0.00 |
| pool | 1 | 1 | ENC | +1.49 | +0.00 | -6.75 | -31.47 |
| pool | 1 | 2 | ECN | +8.71 | -33.19 | -9.73 | +0.00 |
| pool | 1 | 3 | NEC | +20.10 | -28.41 | -5.73 | -35.89 |
| pool | 1 | 4 | NCE | +13.31 | +0.00 | -2.96 | +0.00 |
| pool | 1 | 5 | CEN | +8.59 | +9.87 | -8.41 | -6.95 |
| pool | 1 | 6 | CNE | +20.86 | +23.43 | -11.54 | +23.43 |
