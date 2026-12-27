# Time to a routing target

Original series with a fixed Python offset. No matched timing replays.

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
| arc | first | numpy | 1/2 | 0 | 30.01 | 9.06 | 0.83 |
| arc | first | eager | 0/2 | 1 | 50.00 | 300.07 | 8.90 |
| arc | first | compiled | 0/2 | 0 | 50.00 | 10496.19 | 32.30 |
| arc | warm | numpy | 6/12 | 0 | 26.51 | 4.57 | 0.83 |
| arc | warm | eager | 4/12 | 0 | 38.37 | 36.27 | 8.90 |
| arc | warm | compiled | 5/12 | 0 | 31.77 | 13.62 | 8.90 |
| pool | first | numpy | 0/2 | 0 | 50.00 | 46.90 | 10.43 |
| pool | first | eager | 0/2 | 2 | 50.00 | 308.88 | 18.50 |
| pool | first | compiled | 0/2 | 1 | 50.00 | 9643.00 | 32.90 |
| pool | warm | numpy | 8/12 | 0 | 27.04 | 27.77 | 10.43 |
| pool | warm | eager | 9/12 | 0 | 24.49 | 34.77 | 18.50 |
| pool | warm | compiled | 4/12 | 0 | 36.57 | 17.73 | 18.53 |

## Equal-budget quality

Mean total loss at the end of each run, including misses. The last
column scores only timely first hits on test. It is conditional on
success and unavailable when none arrived. Test counts are 314 for
ARC and 4,887 for pool. The scoring rule charges 20 per error and
three per escalation. No test outcome enters optimization.

| Panel | Phase | Method | Validation | Test | Test at timely hit |
|---|---|---|---:|---:|---:|
| arc | first | numpy | 859.0 | 1143.5 | 1161.0 |
| arc | first | eager | 861.0 | 1135.5 | — |
| arc | first | compiled | 872.0 | 1141.0 | — |
| arc | warm | numpy | 869.2 | 1141.6 | 1148.5 |
| arc | warm | eager | 865.8 | 1135.8 | 1140.0 |
| arc | warm | compiled | 866.0 | 1141.4 | 1138.4 |
| pool | first | numpy | 29054.0 | 29857.0 | — |
| pool | first | eager | 28842.5 | 29887.5 | — |
| pool | first | compiled | 28958.5 | 29881.0 | — |
| pool | warm | numpy | 28950.8 | 29900.2 | 29863.4 |
| pool | warm | eager | 28900.8 | 29906.9 | 29907.4 |
| pool | warm | compiled | 28967.0 | 29883.8 | 29940.0 |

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
| arc | 0 | numpy | 6.55 | 0.00 | 4.57 | 3/6 | 26.45 | 26.46 | 1148.3 |
| arc | 0 | eager | 299.27 | 0.00 | 34.61 | 1/6 | 44.06 | 44.32 | 1132.3 |
| arc | 0 | compiled | 11653.44 | 7730.58 | 15.88 | 1/6 | 42.71 | 54.35 | 1145.0 |
| arc | 1 | numpy | 11.57 | 0.00 | 4.72 | 3/6 | 26.56 | 26.57 | 1134.8 |
| arc | 1 | eager | 300.87 | 0.00 | 36.57 | 3/6 | 32.67 | 32.94 | 1139.2 |
| arc | 1 | compiled | 9338.93 | 6231.74 | 13.19 | 4/6 | 20.83 | 30.15 | 1137.8 |
| pool | 0 | numpy | 55.67 | 0.00 | 24.97 | 5/6 | 20.47 | 20.50 | 29857.0 |
| pool | 0 | eager | 361.58 | 0.00 | 35.80 | 6/6 | 15.17 | 15.49 | 29930.2 |
| pool | 0 | compiled | 9602.87 | 6280.92 | 17.64 | 1/6 | 43.27 | 52.86 | 29913.5 |
| pool | 1 | numpy | 38.13 | 0.00 | 32.45 | 3/6 | 33.60 | 33.61 | 29943.3 |
| pool | 1 | eager | 256.18 | 0.00 | 34.77 | 3/6 | 33.82 | 34.05 | 29883.7 |
| pool | 1 | compiled | 9683.13 | 6510.61 | 17.84 | 3/6 | 29.87 | 39.54 | 29854.0 |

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
| arc | 0 | median | numpy | — | -22.945 | -23.193 to -22.697 |
| arc | 0 | mean | numpy | — | -22.835 | -23.278 to -22.382 |
| arc | 1 | median | numpy | — | -17.792 | -18.123 to -17.460 |
| arc | 1 | mean | numpy | — | -18.147 | -18.372 to -17.905 |
| pool | 0 | median | numpy | 1305 | -2.229 | -2.554 to -1.905 |
| pool | 0 | mean | numpy | 1337 | -2.404 | -3.243 to -1.315 |
| pool | 1 | median | numpy | 662 | +4.950 | +4.534 to +5.366 |
| pool | 1 | mean | numpy | 861 | +1.565 | +0.274 to +4.035 |

## What drove the deadline result?

Warm runs only. Reached counts every hit within the evaluation budget.
Penalty is the contribution of misses and late hits to the capped mean
in ms. The range shows adjusted time saved versus NumPy after dropping
each warm block in turn, including its NumPy run. The cold triplet stays.
These are sensitivity checks, without confidence bounds.

| Panel | Session | Method | Reached | Late | Timely | Penalty | Savings range |
|---|---:|---|---:|---:|---:|---:|---|
| arc | 0 | numpy | 3/6 | 0 | 3 | 25.00 | — |
| arc | 0 | eager | 1/6 | 0 | 1 | 41.67 | -131.1% to -38.1% |
| arc | 0 | compiled | 1/6 | 0 | 1 | 41.67 | -143.2% to -69.3% |
| arc | 1 | numpy | 3/6 | 0 | 3 | 25.00 | — |
| arc | 1 | eager | 3/6 | 0 | 3 | 25.00 | -64.8% to +4.4% |
| arc | 1 | compiled | 4/6 | 0 | 4 | 16.67 | -52.0% to +21.1% |
| pool | 0 | numpy | 5/6 | 0 | 5 | 8.33 | — |
| pool | 0 | eager | 6/6 | 0 | 6 | 0.00 | -6.1% to +36.4% |
| pool | 0 | compiled | 1/6 | 0 | 1 | 41.67 | -253.0% to -130.9% |
| pool | 1 | numpy | 3/6 | 0 | 3 | 25.00 | — |
| pool | 1 | eager | 3/6 | 0 | 3 | 25.00 | -15.7% to +15.5% |
| pool | 1 | compiled | 3/6 | 0 | 3 | 25.00 | -46.7% to +2.6% |

## Within-block differences

GPU minus NumPy in ms. Positive means CPU was faster. Block zero
is first use. Each pair of columns gives complete and capped time.
Orders use N for NumPy, E for eager and C for compiled. Each seed
has its own path. Difficulty can vary within a block.

| Panel | Session | Block | Order | E full | E capped | C full | C capped |
|---|---:|---:|---|---:|---:|---:|---:|
| arc | 0 | 0 | CNE | +292.72 | +0.00 | +11646.89 | +0.00 |
| arc | 0 | 1 | NCE | +24.52 | +0.00 | +10.74 | +0.00 |
| arc | 0 | 2 | ECN | +34.40 | +47.42 | +12.95 | +47.42 |
| arc | 0 | 3 | CEN | +32.82 | -35.64 | +13.47 | +0.00 |
| arc | 0 | 4 | NEC | +32.38 | +46.73 | +11.56 | +46.73 |
| arc | 0 | 5 | ENC | +27.82 | +0.00 | +9.50 | +0.00 |
| arc | 0 | 6 | CNE | +28.15 | +47.12 | +8.98 | +3.38 |
| arc | 1 | 0 | ENC | +289.30 | +39.99 | +9327.36 | +39.99 |
| arc | 1 | 1 | CNE | +30.52 | +12.12 | +8.64 | +4.18 |
| arc | 1 | 2 | NEC | +33.48 | +12.70 | +9.21 | +3.65 |
| arc | 1 | 3 | ECN | +30.62 | -32.91 | +8.14 | -44.75 |
| arc | 1 | 4 | NCE | +34.39 | +0.00 | +10.04 | -42.27 |
| arc | 1 | 5 | ENC | +33.50 | +0.00 | +9.25 | +0.00 |
| arc | 1 | 6 | CEN | +30.02 | +44.76 | +7.70 | +44.76 |
| pool | 0 | 0 | NEC | +305.91 | +0.00 | +9547.20 | +0.00 |
| pool | 0 | 1 | CEN | +1.24 | -1.12 | -11.35 | +38.59 |
| pool | 0 | 2 | NCE | +6.15 | -5.25 | -8.88 | +35.89 |
| pool | 0 | 3 | ENC | +7.99 | +1.56 | -7.00 | +32.10 |
| pool | 0 | 4 | ECN | +17.05 | -2.61 | -5.89 | +31.52 |
| pool | 0 | 5 | CNE | +12.26 | -34.81 | -8.08 | +0.00 |
| pool | 0 | 6 | NEC | +33.85 | +10.41 | -1.70 | -1.27 |
| pool | 1 | 0 | CEN | +218.05 | +0.00 | +9645.00 | +0.00 |
| pool | 1 | 1 | CEN | +2.35 | -21.43 | -17.68 | +0.00 |
| pool | 1 | 2 | NCE | +0.07 | +30.73 | -15.03 | +30.73 |
| pool | 1 | 3 | ECN | +5.07 | +0.00 | -17.52 | -44.90 |
| pool | 1 | 4 | ENC | +2.67 | +0.00 | -14.19 | +0.00 |
| pool | 1 | 5 | NEC | +4.96 | -5.81 | +1.14 | +0.29 |
| pool | 1 | 6 | CNE | +2.59 | -2.15 | -4.05 | -8.49 |
