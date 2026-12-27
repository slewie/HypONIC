# Should we tune the order extractor?

**Keep the default. Local search selected id-11 after 8 attempts. Mean net savings were +3.60% and +2.76% against the two default processes. The pick saved time in 4/6 and 3/6 blocks, respectively.**

Qwen2.5-0.5B-Instruct Q4_K_M on NVIDIA GeForce RTX 4060 Laptop GPU, llama.cpp b13368-7b923e60a. Two concurrent clients, 32,000 synthetic orders and 10 restarts. A switch requires positive net savings in every block and mean savings above 8.10% against both defaults, including after dropping any one block.

Keeping the default without a search costs 1,541.60 s. Following the acceptance rule costs **1,578.54 s** (retain the default after search). That includes 36.947 s already spent on local search. These totals exclude calibration and acceptance. The table prices deploying each eligible pick even if the switch rule rejects it.

## Projected cost if each pick is deployed

| Path | ID served | Eligible / tried | Search (s) | Mean total (s) |
|---|---:|---:|---:|---:|
| default | 23 | — | 0.000 | 1541.60 |
| hand | 10 | — | 0.000 | 1773.44 |
| random-calls | 23 | 3/8 | 49.771 | 1591.37 |
| random-time | 23 | 2/2 | 11.150 | 1552.75 |
| local-calls | 11 | 7/8 | 36.947 | 1483.92 |
| local-time | 23 | 2/2 | 10.453 | 1552.05 |
| tpe-calls | 20 | 7/8 | 41.126 | 1749.42 |
| tpe-time | 23 | 2/2 | 12.929 | 1554.53 |

Each total includes ten deployments and any search charge. One deployment is cold start, warm-up, 100 times the elapsed time for one concurrent wave of 32 orders, and shutdown. These projections assume a stable workload. The two clients overlap. Individual latencies are never added together. The time rows use completed pairs within 18 s. The calls rows include eight evaluations. Only local-calls is the primary comparison. Calibration and acceptance are shared experiment costs.

Before acceptance, the flash attention log check was corrected. The first 18 launches were retained after verification. All final pairs were rerun. The resulting pause may affect selection. Collection used 154.987 s including 27.884 s for 6 superseded launches. Standalone costs exclude those launches.

![Projected deployment time by block](windows.svg)

## What the searches observed

One search per method used seed 3701. Round order was random → local → tpe / random → local → tpe / random → local → tpe / tpe → random → local.

| Method | ID 23 wave (ms) | ID 10 wave (ms) | Calls in 18 s prefix |
|---|---:|---:|---:|
| random | 1,630.38 | 1,942.74 | 2 |
| local | 1,460.68 | 2,542.00 | 2 |
| tpe | 1,862.81 | 2,485.76 | 2 |

Optuna TPE used n_startup_trials=2. Its 8 server evaluations comprised 2 fixed starts, 4 direct proposals and 2 uniform replacements of duplicates. Unsent trials were marked FAIL before dispatch (23 → 5, 20 → 2). Each evaluated setting received its own feedback after the pair completed.

The 18 s rows only replay affordable prefixes of complete pairs. They cannot guarantee a live deadline because the next pair's duration is unknown.
No adaptive proposal entered any timed prefix.

The same default took 27.5% longer in TPE's start than in local's. Replaying TPE with either other starting pair changes its last proposals from 1 and 2 to 15 and 8. Replay stops at that divergence. The six acceptance blocks compare the selected settings from one search each.

## Net time saved and break-even

| Path | Reference | Seconds saved | Mean net | Range (%) | Drop-one (%) | Windows (orders) | Finite range | No gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| hand | primary | -231.84 | -15.43% | -47.23 to -2.03 | -18.11 to -9.07 | none | — | 6/6 |
| hand | control | -244.47 | -16.01% | -35.80 to -1.30 | -18.95 to -12.05 | none | — | 6/6 |
| random-calls | primary | -49.77 | -3.23% | -3.47 to -3.07 | -3.27 to -3.19 | none | — | 6/6 |
| random-calls | control | -49.77 | -3.26% | -3.42 to -3.06 | -3.30 to -3.23 | none | — | 6/6 |
| random-time | primary | -11.15 | -0.72% | -0.78 to -0.69 | -0.73 to -0.71 | none | — | 6/6 |
| random-time | control | -11.15 | -0.73% | -0.77 to -0.69 | -0.74 to -0.72 | none | — | 6/6 |
| local-calls | primary | +57.67 | +3.60% | -3.64 to +8.20 | +2.68 to +5.05 | 4 (12,800) | 3–20 | 1/6 |
| local-calls | control | +45.04 | +2.76% | -6.74 to +8.85 | +1.54 to +4.66 | 5 (16,000) | 3–12 | 1/6 |
| local-time | primary | -10.45 | -0.68% | -0.73 to -0.65 | -0.69 to -0.67 | none | — | 6/6 |
| local-time | control | -10.45 | -0.68% | -0.72 to -0.64 | -0.69 to -0.68 | none | — | 6/6 |
| tpe-calls | primary | -207.83 | -13.72% | -26.31 to -4.83 | -15.50 to -11.21 | none | — | 6/6 |
| tpe-calls | control | -220.46 | -14.54% | -19.78 to -6.92 | -16.07 to -13.50 | none | — | 6/6 |
| tpe-time | primary | -12.93 | -0.84% | -0.90 to -0.80 | -0.85 to -0.83 | none | — | 6/6 |
| tpe-time | control | -12.93 | -0.85% | -0.89 to -0.79 | -0.86 to -0.84 | none | — | 6/6 |

Seconds saved use the difference of mean totals. Percentages average the six paired fractions, each divided by its own default total. The drop-one range omits one block at a time. Break-even divides the one-time search cost by the mean saving per deployment and rounds up to whole windows. The last columns show the range of finite thresholds across individual blocks and how often the deployment saves no time. A retained default uses the same process as its reference, so it only loses the search cost.

## How much validation can the local pick cover?

These scenarios charge different shares of validation to the same local pick. They do not change the registered decision. Each row includes search. Primary and control show seconds saved by deploying the pick, relative to skipping tuning. Rule cost includes the one-time expense even if the default is retained. It uses the primary reference.

| Costs charged | One-time (s) | Rule cost (s) | Primary (s) | Windows (orders) | Control (s) | Windows (orders) |
|---|---:|---:|---:|---:|---:|---:|
| Search alone | 36.947 | 1578.54 | +57.67 | 4 (12,800) | +45.04 | 5 (16,000) |
| Add calibration | 73.225 | 1614.82 | +21.39 | 8 (25,600) | +8.76 | 9 (28,800) |
| Calibration and 18 launches | 129.304 | 1670.90 | -34.68 | 14 (44,800) | -47.32 | 16 (51,200) |
| Calibration and full acceptance | 174.592 | 1716.19 | -79.97 | 19 (60,800) | -92.61 | 22 (70,400) |

The smaller acceptance estimate sums process and journal costs for the local pick and both defaults, excluding shared setup. The last row assigns all acceptance work to one search as a sensitivity check only.

Each process served one measured wave after warm-up. The projection repeats that duration 100 times per deployment. Holding other clocks fixed, the table gives the change in mean local wave duration that would erase the net difference for search alone. A negative change requires faster service.

| Reference | Wave change to break even | Net range dropping one order pair |
|---|---:|---:|
| primary | +57.67 ms (+4.03%) | +1.31% to +6.63% |
| control | +45.04 ms (+3.15%) | +1.93% to +4.18% |

Each omission removes one randomized launch order and its reversal together. These are descriptive ranges. Sustained service was not measured.

## Acceptance

| Label | Eligible waves | Correct / answered | Errors / unobserved | Mean correct/s | Worst p95 first / end (ms) | Peak RAM / VRAM (MiB) | Mean rate difference [range] | Drop-one range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 6/6 | 192/192 | 0 / 0 | 21.19 | 78.8 / 125.7 | 927.5 / 804.6 | +0.18 [-1.80 to +1.79] | -0.14 to +0.58 |
| id-10 | 6/6 | 192/192 | 0 / 0 | 18.40 | 98.1 / 156.9 | 915.5 / 784.6 | -2.61 [-7.26 to -0.44] | -3.05 to -1.69 |
| id-11 | 6/6 | 192/192 | 0 / 0 | 22.37 | 62.1 / 116.0 | 920.1 / 796.6 | +1.36 [-0.24 to +2.46] | +1.14 to +1.68 |
| id-20 | 6/6 | 192/192 | 0 / 0 | 18.95 | 80.4 / 136.6 | 1164.7 / 858.6 | -2.06 [-4.32 to -0.43] | -2.39 to -1.61 |
| primary | 6/6 | 192/192 | 0 / 0 | 21.01 | 79.4 / 140.4 | 932.2 / 804.6 | +0.00 [+0.00 to +0.00] | +0.00 to +0.00 |

Accuracy counts returned answers. Request errors and unobserved orders are separate. A telemetry failure preserves recorded answers and disqualifies the process. Rates are correct orders per second. Differences use the primary default within each block. A missing p95 is shown as a dash. Failed processes remain in the [process table](acceptance.csv). A setting must pass all six blocks to qualify. Both defaults must pass for relative claims.

The [block costs](prices.csv) separate individual process results from full path eligibility. Ineligible paths have no projected total. Times use milliseconds. One search seed, one host and six blocks cannot establish an optimizer ranking. The two default processes measure run variation. The ranges describe observed blocks only.
