# Does local search improve capped prompt latency?

## Primary comparison

Success means an eligible selection within 5% of the best eligible second-pass time. Both methods get 20 unique calls and the same five starting IDs. Each row uses 50 paired starts. Positive differences favor local. A tie includes joint misses and joint successes.

| Model | Local | TPE-5 | Difference pp [95% interval] | Wins/ties/losses |
|---|---:|---:|---:|---:|
| smol | 50/50 | 50/50 | +0.0 [+0.0, +0.0] | 0/50/0 |
| qwen | 50/50 | 50/50 | +0.0 [+0.0, +0.0] | 0/50/0 |

**Retain the original GPU comparison baselines. Local did not meet the two-model rule.** The [fixed criterion](protocol.json) requires at least +5 percentage points and a positive lower bound separately on both models. No result is pooled across models.

![Success rates on the capped long profile](success.svg)

## What varies

The 95% percentile intervals resample paired seed outcomes 20,000 times with seed 6508. They describe search variability conditional on the two fixed panels. A zero-width interval means the observed paired differences were constant. Repeated selections of one ID reuse one time. Profiles share processes and the 10-call prefix belongs to the same 20-call path. See [fresh blocks and default ranges](transfer.md) for hardware variability. All other comparisons are exploratory, without multiplicity adjustment.

## Reading the tables

Long is PG1536+24. Decode is PG128+96. Limited applies the device cap to long. TPE means batches of five, tpe1 gives immediate feedback. Random samples without replacement in both modes. Raw charges repeated calls. Unsuccessful starts stay in the hit denominator. Gap means and medians condition on a feasible checked pick. First feasible time includes the whole first successful training batch and averages only starts that found one. Total seconds sum first-pass process costs for each call and measured coordinator overhead. Proposal ms include feedback handling. Confirmation is separate. IDs count distinct selected configurations.

## Exploratory sensitivity checks

If all 50 paired outcomes agree, the bootstrap interval collapses. Under independent starts on fixed tables, the exact one-sided 95% upper bound on the probability of disagreement is 1 − 0.05^(1/50) = 5.82%. This also bounds the absolute difference in success probabilities. Agreement in this sample does not establish equivalence.

### Uniform sampling without replacement

Exact capped success probability when choosing the best feasible first-pass observation from a uniform subset. For training rank i (zero based), C(23 − i, n − 1) subsets select that ID in the absence of ties. Only selections that succeed on pass two contribute. Training ties use the first sampled member.

| Model | 10 calls | 20 calls |
|---|---:|---:|
| smol | 67.03% | 97.83% |
| qwen | 75.59% | 98.01% |

### Sensitivity to one shared observation

For decode only, replace the second-pass timing of ID 23 with the median of the four effective default controls. Recompute the reference minimum and rescore the same unique selections. Counts show recorded → substituted hits out of 50. The primary analysis retains the original observations.

| Model | Calls | ID 23 ms | Control median ms | Local | TPE-5 |
|---|---:|---:|---:|---:|---:|
| smol | 10 | 244.47 | 234.27 | 13 → 50 | 37 → 50 |
| smol | 20 | 244.47 | 234.27 | 0 → 50 | 10 → 50 |
| qwen | 10 | 519.78 | 520.54 | 50 → 50 | 43 → 43 |
| qwen | 20 | 519.78 | 520.54 | 50 → 50 | 50 → 50 |

### Within-block latency differences

Fresh capped finalists, in protocol block order. Each difference is the long time of A minus B in milliseconds. Negative favors A. A dash means either point exceeded the cap. The three blocks share the same device.

| Model | A | B | 6503 | 6504 | 6505 |
|---|---:|---:|---:|---:|---:|
| smol | 3 | 9 | +9.33 | +31.98 | +37.18 |
| smol | 3 | 21 | +11.71 | +11.92 | +36.30 |
| smol | 9 | 21 | +2.39 | -20.06 | -0.88 |
| qwen | 9 | 21 | -0.62 | -18.10 | +5.95 |

## Default settings and repeated choices

Long and decode results at 20 unique calls, without a cap. Default is the median of four second-pass controls. The modal choice is the most frequent ID for local search. A negative saving means default was faster. A single ID can account for many misses or hits.

| Model | Profile | Default ms | Local modal ID | Starts | First ms | Checked ms | Saving ms |
|---|---|---:|---:|---:|---:|---:|---:|
| smol | long | 135.29 | 11 | 50 | 130.23 | 129.98 | +5.31 |
| smol | decode | 234.27 | 23 | 50 | 232.94 | 244.47 | -10.20 |
| qwen | long | 273.76 | 11 | 50 | 275.18 | 275.92 | -2.17 |
| qwen | decode | 520.54 | 11 | 50 | 522.03 | 528.45 | -7.91 |

## From replay to live search

Exploratory seed 1000, capped long workload, 20 unique calls. The table and live runs share a start, but live runs collect their own measurements. Each fresh ID is timed in three shuffled blocks. The standalone cost includes the full three checks even for shared IDs. A dash indicates missing timing or no selection.

| Model | Method | Table ID | Live ID | Fresh long ms [range] | Cap passes | Search + checks s |
|---|---|---:|---:|---:|---:|---:|
| smol | random | 9 | 9 | 214.63 [194.79, 238.31] | 3/3 | 73.30 |
| smol | tpe1 | 9 | 9 | 214.63 [194.79, 238.31] | 3/3 | 74.04 |
| smol | local | 9 | 21 | 234.69 [195.67, 235.92] | 3/3 | 71.75 |
| smol | tpe | 9 | 3 | 246.61 [231.97, 247.63] | 3/3 | 75.46 |
| qwen | random | 21 | 9 | 349.14 [345.73, 349.17] | 3/3 | 127.38 |
| qwen | tpe1 | 21 | 9 | 349.14 [345.73, 349.17] | 3/3 | 131.32 |
| qwen | local | 21 | 21 | 346.36 [343.19, 367.28] | 3/3 | 127.50 |
| qwen | tpe | 21 | 21 | 346.36 [343.19, 367.28] | 3/3 | 123.59 |

## Smol

| Profile | Mode | Calls | Method | Hit / 50 | Feasible / 50 | Gap mean / median % | First feasible s (count) | Total s | Proposal ms | IDs | Modal ID (count) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| long | unique | 10 | local | 47 | 50 | 2.44 / 0.00 | 16.10 (50) | 30.97 | 2.20 | 4 | 11 (35) |
| long | unique | 10 | tpe | 38 | 50 | 5.06 / 0.00 | 16.10 (50) | 31.81 | 25.90 | 5 | 11 (33) |
| long | unique | 10 | tpe1 | 35 | 50 | 7.80 / 0.00 | 3.20 (50) | 31.83 | 27.13 | 6 | 11 (32) |
| long | unique | 10 | random | 36 | 50 | 10.43 / 3.57 | 16.10 (50) | 32.05 | 2.14 | 6 | 11 (23) |
| long | unique | 20 | local | 50 | 50 | 0.00 / 0.00 | 16.10 (50) | 62.85 | 3.56 | 1 | 11 (50) |
| long | unique | 20 | tpe | 49 | 50 | 0.36 / 0.00 | 16.10 (50) | 64.31 | 74.87 | 3 | 11 (47) |
| long | unique | 20 | tpe1 | 48 | 50 | 0.65 / 0.00 | 3.20 (50) | 64.42 | 78.17 | 3 | 11 (45) |
| long | unique | 20 | random | 49 | 50 | 0.50 / 0.00 | 16.10 (50) | 64.56 | 3.36 | 3 | 11 (45) |
| long | raw | 10 | local | 47 | 50 | 2.44 / 0.00 | 16.10 (50) | 30.97 | 2.61 | 4 | 11 (35) |
| long | raw | 10 | tpe | 35 | 50 | 7.80 / 0.00 | 16.10 (50) | 31.55 | 25.67 | 5 | 11 (30) |
| long | raw | 10 | tpe1 | 35 | 50 | 7.24 / 0.00 | 3.20 (50) | 31.29 | 27.42 | 5 | 11 (33) |
| long | raw | 10 | random | 36 | 50 | 10.43 / 3.57 | 16.10 (50) | 32.05 | 2.12 | 6 | 11 (23) |
| long | raw | 20 | local | 50 | 50 | 0.00 / 0.00 | 16.10 (50) | 62.85 | 3.96 | 1 | 11 (50) |
| long | raw | 20 | tpe | 49 | 50 | 0.43 / 0.00 | 16.10 (50) | 61.90 | 74.35 | 3 | 11 (46) |
| long | raw | 20 | tpe1 | 49 | 50 | 0.43 / 0.00 | 3.20 (50) | 60.96 | 76.17 | 3 | 11 (46) |
| long | raw | 20 | random | 49 | 50 | 0.50 / 0.00 | 16.10 (50) | 64.56 | 3.31 | 3 | 11 (45) |
| decode | unique | 10 | local | 13 | 50 | 4.46 / 5.86 | 16.10 (50) | 31.10 | 1.95 | 4 | 23 (37) |
| decode | unique | 10 | tpe | 37 | 50 | 2.04 / 0.57 | 16.10 (50) | 31.91 | 23.79 | 6 | 11 (23) |
| decode | unique | 10 | tpe1 | 34 | 50 | 2.21 / 0.57 | 3.20 (50) | 31.83 | 24.13 | 4 | 11 (18) |
| decode | unique | 10 | random | 25 | 50 | 3.39 / 4.96 | 16.10 (50) | 32.05 | 1.89 | 7 | 23 (24) |
| decode | unique | 20 | local | 0 | 50 | 5.86 / 5.86 | 16.10 (50) | 63.40 | 3.19 | 1 | 23 (50) |
| decode | unique | 20 | tpe | 10 | 50 | 4.80 / 5.86 | 16.10 (50) | 64.49 | 68.64 | 3 | 23 (40) |
| decode | unique | 20 | tpe1 | 12 | 50 | 4.58 / 5.86 | 3.20 (50) | 64.59 | 70.06 | 3 | 23 (38) |
| decode | unique | 20 | random | 10 | 50 | 4.80 / 5.86 | 16.10 (50) | 64.56 | 2.98 | 3 | 23 (40) |
| decode | raw | 10 | local | 13 | 50 | 4.46 / 5.86 | 16.10 (50) | 31.10 | 2.00 | 4 | 23 (37) |
| decode | raw | 10 | tpe | 40 | 50 | 1.71 / 0.57 | 16.10 (50) | 31.65 | 23.16 | 5 | 11 (23) |
| decode | raw | 10 | tpe1 | 39 | 50 | 1.74 / 0.57 | 3.20 (50) | 31.43 | 23.88 | 5 | 11 (21) |
| decode | raw | 10 | random | 25 | 50 | 3.39 / 4.96 | 16.10 (50) | 32.05 | 1.91 | 7 | 23 (24) |
| decode | raw | 20 | local | 0 | 50 | 5.86 / 5.86 | 16.10 (50) | 63.40 | 3.23 | 1 | 23 (50) |
| decode | raw | 20 | tpe | 16 | 50 | 4.14 / 5.86 | 16.10 (50) | 62.43 | 67.02 | 3 | 23 (34) |
| decode | raw | 20 | tpe1 | 24 | 50 | 3.27 / 5.86 | 3.20 (50) | 61.92 | 67.04 | 3 | 23 (26) |
| decode | raw | 20 | random | 10 | 50 | 4.80 / 5.86 | 16.10 (50) | 64.56 | 2.99 | 3 | 23 (40) |
| limited | unique | 10 | local | 37 | 50 | 5.66 / 0.00 | 16.10 (50) | 31.43 | 1.73 | 4 | 9 (36) |
| limited | unique | 10 | tpe | 36 | 50 | 6.36 / 0.00 | 16.10 (50) | 31.98 | 18.79 | 5 | 9 (26) |
| limited | unique | 10 | tpe1 | 38 | 50 | 5.58 / 1.27 | 4.36 (50) | 32.05 | 18.96 | 5 | 9 (25) |
| limited | unique | 10 | random | 34 | 50 | 8.58 / 2.53 | 16.10 (50) | 32.05 | 1.69 | 6 | 9 (19) |
| limited | unique | 20 | local | 50 | 50 | 0.00 / 0.00 | 16.10 (50) | 64.02 | 2.82 | 1 | 9 (50) |
| limited | unique | 20 | tpe | 50 | 50 | 0.20 / 0.00 | 16.10 (50) | 64.75 | 54.55 | 2 | 9 (46) |
| limited | unique | 20 | tpe1 | 50 | 50 | 0.00 / 0.00 | 4.36 (50) | 64.72 | 55.58 | 1 | 9 (50) |
| limited | unique | 20 | random | 50 | 50 | 0.35 / 0.00 | 16.10 (50) | 64.56 | 2.70 | 2 | 9 (43) |
| limited | raw | 10 | local | 37 | 50 | 5.66 / 0.00 | 16.10 (50) | 31.43 | 1.75 | 4 | 9 (36) |
| limited | raw | 10 | tpe | 37 | 50 | 6.36 / 0.00 | 16.10 (50) | 31.92 | 18.71 | 6 | 9 (27) |
| limited | raw | 10 | tpe1 | 38 | 50 | 5.93 / 0.00 | 4.36 (50) | 31.92 | 18.72 | 6 | 9 (26) |
| limited | raw | 10 | random | 34 | 50 | 8.58 / 2.53 | 16.10 (50) | 32.05 | 1.69 | 6 | 9 (19) |
| limited | raw | 20 | local | 50 | 50 | 0.00 / 0.00 | 16.10 (50) | 64.02 | 2.86 | 1 | 9 (50) |
| limited | raw | 20 | tpe | 50 | 50 | 0.15 / 0.00 | 16.10 (50) | 63.61 | 52.86 | 2 | 9 (47) |
| limited | raw | 20 | tpe1 | 49 | 50 | 0.61 / 0.00 | 4.36 (50) | 63.30 | 53.30 | 3 | 9 (45) |
| limited | raw | 20 | random | 50 | 50 | 0.35 / 0.00 | 16.10 (50) | 64.56 | 2.65 | 2 | 9 (43) |

### Paired local minus comparator

| Profile | Mode | Calls | Comparator | Difference pp [95% interval] | W/T/L |
|---|---|---:|---|---:|---:|
| long | unique | 10 | tpe | +18.0 [+4.0, +32.0] | 11/37/2 |
| long | unique | 10 | tpe1 | +24.0 [+10.0, +38.0] | 14/34/2 |
| long | unique | 10 | random | +22.0 [+8.0, +36.0] | 13/35/2 |
| long | unique | 20 | tpe | +2.0 [+0.0, +6.0] | 1/49/0 |
| long | unique | 20 | tpe1 | +4.0 [+0.0, +10.0] | 2/48/0 |
| long | unique | 20 | random | +2.0 [+0.0, +6.0] | 1/49/0 |
| long | raw | 10 | tpe | +24.0 [+10.0, +38.0] | 14/34/2 |
| long | raw | 10 | tpe1 | +24.0 [+10.0, +38.0] | 14/34/2 |
| long | raw | 10 | random | +22.0 [+8.0, +36.0] | 13/35/2 |
| long | raw | 20 | tpe | +2.0 [+0.0, +6.0] | 1/49/0 |
| long | raw | 20 | tpe1 | +2.0 [+0.0, +6.0] | 1/49/0 |
| long | raw | 20 | random | +2.0 [+0.0, +6.0] | 1/49/0 |
| decode | unique | 10 | tpe | -48.0 [-64.0, -32.0] | 2/22/26 |
| decode | unique | 10 | tpe1 | -42.0 [-58.0, -26.0] | 2/25/23 |
| decode | unique | 10 | random | -24.0 [-42.0, -6.0] | 6/26/18 |
| decode | unique | 20 | tpe | -20.0 [-32.0, -10.0] | 0/40/10 |
| decode | unique | 20 | tpe1 | -24.0 [-36.0, -12.0] | 0/38/12 |
| decode | unique | 20 | random | -20.0 [-32.0, -10.0] | 0/40/10 |
| decode | raw | 10 | tpe | -54.0 [-68.0, -40.0] | 0/23/27 |
| decode | raw | 10 | tpe1 | -52.0 [-66.0, -38.0] | 0/24/26 |
| decode | raw | 10 | random | -24.0 [-42.0, -6.0] | 6/26/18 |
| decode | raw | 20 | tpe | -32.0 [-46.0, -20.0] | 0/34/16 |
| decode | raw | 20 | tpe1 | -48.0 [-62.0, -34.0] | 0/26/24 |
| decode | raw | 20 | random | -20.0 [-32.0, -10.0] | 0/40/10 |
| limited | unique | 10 | tpe | +2.0 [-14.0, +16.0] | 8/35/7 |
| limited | unique | 10 | tpe1 | -2.0 [-18.0, +14.0] | 8/33/9 |
| limited | unique | 10 | random | +6.0 [-8.0, +20.0] | 8/37/5 |
| limited | unique | 20 | tpe | +0.0 [+0.0, +0.0] | 0/50/0 |
| limited | unique | 20 | tpe1 | +0.0 [+0.0, +0.0] | 0/50/0 |
| limited | unique | 20 | random | +0.0 [+0.0, +0.0] | 0/50/0 |
| limited | raw | 10 | tpe | +0.0 [-14.0, +14.0] | 7/36/7 |
| limited | raw | 10 | tpe1 | -2.0 [-18.0, +14.0] | 8/33/9 |
| limited | raw | 10 | random | +6.0 [-8.0, +20.0] | 8/37/5 |
| limited | raw | 20 | tpe | +0.0 [+0.0, +0.0] | 0/50/0 |
| limited | raw | 20 | tpe1 | +2.0 [+0.0, +6.0] | 1/49/0 |
| limited | raw | 20 | random | +0.0 [+0.0, +0.0] | 0/50/0 |

## Qwen

| Profile | Mode | Calls | Method | Hit / 50 | Feasible / 50 | Gap mean / median % | First feasible s (count) | Total s | Proposal ms | IDs | Modal ID (count) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| long | unique | 10 | local | 49 | 50 | 0.47 / 0.22 | 27.92 (50) | 54.40 | 2.29 | 3 | 11 (29) |
| long | unique | 10 | tpe | 38 | 50 | 4.68 / 0.22 | 27.92 (50) | 55.27 | 27.78 | 6 | 11 (32) |
| long | unique | 10 | tpe1 | 37 | 50 | 5.09 / 0.22 | 5.68 (50) | 55.37 | 27.93 | 6 | 11 (31) |
| long | unique | 10 | random | 36 | 50 | 5.93 / 0.22 | 27.92 (50) | 55.69 | 2.34 | 7 | 11 (23) |
| long | unique | 20 | local | 50 | 50 | 0.22 / 0.22 | 27.92 (50) | 109.09 | 3.72 | 1 | 11 (50) |
| long | unique | 20 | tpe | 50 | 50 | 0.20 / 0.22 | 27.92 (50) | 111.54 | 80.11 | 2 | 11 (47) |
| long | unique | 20 | tpe1 | 49 | 50 | 0.54 / 0.22 | 5.68 (50) | 111.26 | 83.00 | 3 | 11 (46) |
| long | unique | 20 | random | 49 | 50 | 0.54 / 0.22 | 27.92 (50) | 111.88 | 3.67 | 3 | 11 (45) |
| long | raw | 10 | local | 49 | 50 | 0.47 / 0.22 | 27.92 (50) | 54.40 | 2.46 | 3 | 11 (29) |
| long | raw | 10 | tpe | 34 | 50 | 6.38 / 0.22 | 27.92 (50) | 55.01 | 28.88 | 7 | 11 (29) |
| long | raw | 10 | tpe1 | 32 | 50 | 7.03 / 0.22 | 5.68 (50) | 54.98 | 27.70 | 6 | 11 (26) |
| long | raw | 10 | random | 36 | 50 | 5.93 / 0.22 | 27.92 (50) | 55.69 | 2.20 | 7 | 11 (23) |
| long | raw | 20 | local | 50 | 50 | 0.22 / 0.22 | 27.92 (50) | 109.09 | 3.94 | 1 | 11 (50) |
| long | raw | 20 | tpe | 50 | 50 | 0.19 / 0.22 | 27.92 (50) | 108.64 | 79.71 | 2 | 11 (45) |
| long | raw | 20 | tpe1 | 48 | 50 | 0.87 / 0.22 | 5.68 (50) | 107.58 | 78.88 | 3 | 11 (43) |
| long | raw | 20 | random | 49 | 50 | 0.54 / 0.22 | 27.92 (50) | 111.88 | 3.47 | 3 | 11 (45) |
| decode | unique | 10 | local | 50 | 50 | 1.75 / 1.67 | 27.92 (50) | 54.28 | 2.12 | 5 | 11 (30) |
| decode | unique | 10 | tpe | 43 | 50 | 2.28 / 1.67 | 27.92 (50) | 55.36 | 24.67 | 6 | 11 (30) |
| decode | unique | 10 | tpe1 | 44 | 50 | 2.26 / 1.67 | 5.68 (50) | 55.37 | 25.50 | 5 | 11 (29) |
| decode | unique | 10 | random | 41 | 50 | 2.47 / 1.93 | 27.92 (50) | 55.69 | 2.13 | 7 | 11 (23) |
| decode | unique | 20 | local | 50 | 50 | 1.67 / 1.67 | 27.92 (50) | 108.98 | 3.46 | 1 | 11 (50) |
| decode | unique | 20 | tpe | 50 | 50 | 1.68 / 1.67 | 27.92 (50) | 111.35 | 72.94 | 2 | 11 (47) |
| decode | unique | 20 | tpe1 | 50 | 50 | 1.69 / 1.67 | 5.68 (50) | 111.09 | 75.17 | 2 | 11 (45) |
| decode | unique | 20 | random | 48 | 50 | 1.84 / 1.67 | 27.92 (50) | 111.88 | 3.31 | 3 | 11 (45) |
| decode | raw | 10 | local | 50 | 50 | 1.75 / 1.67 | 27.92 (50) | 54.28 | 2.17 | 5 | 11 (30) |
| decode | raw | 10 | tpe | 43 | 50 | 2.30 / 1.67 | 27.92 (50) | 54.94 | 24.57 | 6 | 11 (29) |
| decode | raw | 10 | tpe1 | 44 | 50 | 2.30 / 1.67 | 5.68 (50) | 54.92 | 24.57 | 5 | 11 (29) |
| decode | raw | 10 | random | 41 | 50 | 2.47 / 1.93 | 27.92 (50) | 55.69 | 2.07 | 7 | 11 (23) |
| decode | raw | 20 | local | 50 | 50 | 1.67 / 1.67 | 27.92 (50) | 108.98 | 3.53 | 1 | 11 (50) |
| decode | raw | 20 | tpe | 49 | 50 | 1.76 / 1.67 | 27.92 (50) | 108.34 | 70.17 | 3 | 11 (46) |
| decode | raw | 20 | tpe1 | 49 | 50 | 1.78 / 1.67 | 5.68 (50) | 107.25 | 69.90 | 3 | 11 (42) |
| decode | raw | 20 | random | 48 | 50 | 1.84 / 1.67 | 27.92 (50) | 111.88 | 3.23 | 3 | 11 (45) |
| limited | unique | 10 | local | 47 | 50 | 1.51 / 0.14 | 27.92 (50) | 54.83 | 2.34 | 4 | 21 (29) |
| limited | unique | 10 | tpe | 40 | 50 | 3.56 / 0.14 | 27.92 (50) | 55.55 | 25.35 | 6 | 21 (25) |
| limited | unique | 10 | tpe1 | 44 | 50 | 2.40 / 0.14 | 7.64 (50) | 55.41 | 25.68 | 5 | 21 (30) |
| limited | unique | 10 | random | 38 | 50 | 4.82 / 0.14 | 27.92 (50) | 55.69 | 2.32 | 6 | 21 (24) |
| limited | unique | 20 | local | 50 | 50 | 0.14 / 0.14 | 27.92 (50) | 110.29 | 3.81 | 1 | 21 (50) |
| limited | unique | 20 | tpe | 50 | 50 | 0.33 / 0.14 | 27.92 (50) | 111.72 | 73.69 | 2 | 21 (46) |
| limited | unique | 20 | tpe1 | 50 | 50 | 0.33 / 0.14 | 7.64 (50) | 111.64 | 75.56 | 2 | 21 (46) |
| limited | unique | 20 | random | 49 | 50 | 0.52 / 0.14 | 27.92 (50) | 111.88 | 3.65 | 3 | 21 (46) |
| limited | raw | 10 | local | 47 | 50 | 1.51 / 0.14 | 27.92 (50) | 54.83 | 2.34 | 4 | 21 (29) |
| limited | raw | 10 | tpe | 42 | 50 | 3.16 / 0.14 | 27.92 (50) | 55.32 | 25.70 | 7 | 21 (28) |
| limited | raw | 10 | tpe1 | 43 | 50 | 2.67 / 0.14 | 7.64 (50) | 55.19 | 25.63 | 6 | 21 (31) |
| limited | raw | 10 | random | 38 | 50 | 4.82 / 0.14 | 27.92 (50) | 55.69 | 2.23 | 6 | 21 (24) |
| limited | raw | 20 | local | 50 | 50 | 0.14 / 0.14 | 27.92 (50) | 110.29 | 3.81 | 1 | 21 (50) |
| limited | raw | 20 | tpe | 50 | 50 | 0.33 / 0.14 | 27.92 (50) | 109.17 | 72.16 | 2 | 21 (46) |
| limited | raw | 20 | tpe1 | 49 | 50 | 0.43 / 0.14 | 7.64 (50) | 109.02 | 72.50 | 3 | 21 (48) |
| limited | raw | 20 | random | 49 | 50 | 0.52 / 0.14 | 27.92 (50) | 111.88 | 3.51 | 3 | 21 (46) |

### Paired local minus comparator

| Profile | Mode | Calls | Comparator | Difference pp [95% interval] | W/T/L |
|---|---|---:|---|---:|---:|
| long | unique | 10 | tpe | +22.0 [+10.0, +34.0] | 12/37/1 |
| long | unique | 10 | tpe1 | +24.0 [+12.0, +38.0] | 13/36/1 |
| long | unique | 10 | random | +26.0 [+12.0, +40.0] | 14/35/1 |
| long | unique | 20 | tpe | +0.0 [+0.0, +0.0] | 0/50/0 |
| long | unique | 20 | tpe1 | +2.0 [+0.0, +6.0] | 1/49/0 |
| long | unique | 20 | random | +2.0 [+0.0, +6.0] | 1/49/0 |
| long | raw | 10 | tpe | +30.0 [+16.0, +44.0] | 16/33/1 |
| long | raw | 10 | tpe1 | +34.0 [+20.0, +48.0] | 18/31/1 |
| long | raw | 10 | random | +26.0 [+12.0, +40.0] | 14/35/1 |
| long | raw | 20 | tpe | +0.0 [+0.0, +0.0] | 0/50/0 |
| long | raw | 20 | tpe1 | +4.0 [+0.0, +10.0] | 2/48/0 |
| long | raw | 20 | random | +2.0 [+0.0, +6.0] | 1/49/0 |
| decode | unique | 10 | tpe | +14.0 [+6.0, +24.0] | 7/43/0 |
| decode | unique | 10 | tpe1 | +12.0 [+4.0, +22.0] | 6/44/0 |
| decode | unique | 10 | random | +18.0 [+8.0, +30.0] | 9/41/0 |
| decode | unique | 20 | tpe | +0.0 [+0.0, +0.0] | 0/50/0 |
| decode | unique | 20 | tpe1 | +0.0 [+0.0, +0.0] | 0/50/0 |
| decode | unique | 20 | random | +4.0 [+0.0, +10.0] | 2/48/0 |
| decode | raw | 10 | tpe | +14.0 [+6.0, +24.0] | 7/43/0 |
| decode | raw | 10 | tpe1 | +12.0 [+4.0, +22.0] | 6/44/0 |
| decode | raw | 10 | random | +18.0 [+8.0, +30.0] | 9/41/0 |
| decode | raw | 20 | tpe | +2.0 [+0.0, +6.0] | 1/49/0 |
| decode | raw | 20 | tpe1 | +2.0 [+0.0, +6.0] | 1/49/0 |
| decode | raw | 20 | random | +4.0 [+0.0, +10.0] | 2/48/0 |
| limited | unique | 10 | tpe | +14.0 [+6.0, +24.0] | 7/43/0 |
| limited | unique | 10 | tpe1 | +6.0 [-2.0, +16.0] | 4/45/1 |
| limited | unique | 10 | random | +18.0 [+8.0, +30.0] | 9/41/0 |
| limited | unique | 20 | tpe | +0.0 [+0.0, +0.0] | 0/50/0 |
| limited | unique | 20 | tpe1 | +0.0 [+0.0, +0.0] | 0/50/0 |
| limited | unique | 20 | random | +2.0 [+0.0, +6.0] | 1/49/0 |
| limited | raw | 10 | tpe | +10.0 [+2.0, +18.0] | 5/45/0 |
| limited | raw | 10 | tpe1 | +8.0 [+0.0, +18.0] | 5/44/1 |
| limited | raw | 10 | random | +18.0 [+8.0, +30.0] | 9/41/0 |
| limited | raw | 20 | tpe | +0.0 [+0.0, +0.0] | 0/50/0 |
| limited | raw | 20 | tpe1 | +2.0 [+0.0, +6.0] | 1/49/0 |
| limited | raw | 20 | random | +2.0 [+0.0, +6.0] | 1/49/0 |

## Development controls

Exploratory changes on the original M6 training and scoring passes. Each cell gives the change in hits out of ten common seeds, in short / long / capped order. All rows except duplicate control use the unique setting. Fixed uses a 30,000 ms penalty. The balanced start changes initialization. Uniform filling is the random control. Differences across these dependent rows do not add.

| Change | Comparison | 10 calls | 20 calls |
|---|---|---:|---:|
| Start | balanced minus local | +0 / +0 / -4 | +0 / +0 / -1 |
| Duplicate control | tpe minus tpe raw | -1 / +0 / +0 | +1 / +0 / -1 |
| Duplicate control | ga minus ga raw | +0 / +1 / +0 | +1 / +0 / +0 |
| Duplicate control | discrete_ga minus discrete_ga raw | +1 / +0 / +0 | +1 / +1 / +3 |
| Excess feedback | local minus fixed | — / — / -1 | — / — / -1 |
| Selection | rank_ga minus ga | +0 / +0 / -1 | -1 / +0 / -1 |
| Crossover | discrete_ga minus no_cross | -1 / -1 / +0 | -1 / +0 / +0 |
| Mutation | discrete_ga minus no_mutation | -1 / -1 / -2 | +1 / +0 / +1 |
| Local slots | memetic minus discrete_ga | +1 / +0 / +1 | +1 / +0 / -2 |
| Genetic slots | memetic minus local | +0 / +1 / -1 | +0 / +0 / -2 |
| Neighbors | local minus uniform | +0 / +0 / +2 | +3 / +1 / +2 |

## Matched time on validation

Exploratory RouterBench quality-floor comparison. Each call is priced by the corresponding policy's elapsed increment in the exhaustive validation sweep, plus recorded search overhead. The horizon is the shortest time to the indicated budget per seed among the nine methods. A method can make fewer calls within that time. Incomplete batches cannot select a winner. A zero-call prefix counts as unsuccessful. Differences of microseconds are machine-dependent.

| Budget | Mode | Method | Mean completed | Feasible / 10 | Mean feasible cost (nanodollars) |
|---:|---|---|---:|---:|---:|
| 20 | raw | random | 15.0 | 9 | 8196648333.33 |
| 20 | raw | ga | 9.0 | 9 | 8245976444.44 |
| 20 | raw | pso | 11.0 | 9 | 8218286111.11 |
| 20 | raw | iwpso | 11.0 | 10 | 8238191900.00 |
| 20 | raw | tpe1 | 9.7 | 10 | 8238191900.00 |
| 20 | raw | tpe | 8.0 | 8 | 8258762750.00 |
| 20 | raw | local | 10.0 | 10 | 8238191900.00 |
| 20 | raw | discrete_ga | 10.0 | 10 | 8238191900.00 |
| 20 | raw | memetic | 11.0 | 10 | 8237719800.00 |
| 20 | unique | random | 17.0 | 10 | 8182052300.00 |
| 20 | unique | ga | 10.0 | 10 | 8238191900.00 |
| 20 | unique | pso | 10.0 | 10 | 8238191900.00 |
| 20 | unique | iwpso | 12.0 | 10 | 8238191900.00 |
| 20 | unique | tpe1 | 9.9 | 10 | 8275145000.00 |
| 20 | unique | tpe | 9.0 | 9 | 8238499777.78 |
| 20 | unique | local | 10.0 | 10 | 8238191900.00 |
| 20 | unique | discrete_ga | 11.0 | 10 | 8238191900.00 |
| 20 | unique | memetic | 10.0 | 10 | 8238191900.00 |
| 60 | raw | random | 52.0 | 9 | 8004654000.00 |
| 60 | raw | ga | 42.0 | 10 | 8131839700.00 |
| 60 | raw | pso | 48.0 | 10 | 8127464400.00 |
| 60 | raw | iwpso | 51.0 | 10 | 8051656100.00 |
| 60 | raw | tpe1 | 11.0 | 10 | 8220771100.00 |
| 60 | raw | tpe | 10.0 | 10 | 8238191900.00 |
| 60 | raw | local | 47.0 | 10 | 8064442300.00 |
| 60 | raw | discrete_ga | 48.0 | 10 | 8033372200.00 |
| 60 | raw | memetic | 46.0 | 10 | 8022935400.00 |
| 60 | unique | random | 56.0 | 10 | 8016972400.00 |
| 60 | unique | ga | 47.0 | 10 | 8073205600.00 |
| 60 | unique | pso | 51.0 | 10 | 8061640200.00 |
| 60 | unique | iwpso | 51.0 | 10 | 8021205000.00 |
| 60 | unique | tpe1 | 11.2 | 10 | 8220771100.00 |
| 60 | unique | tpe | 10.0 | 10 | 8238191900.00 |
| 60 | unique | local | 51.0 | 10 | 8043524500.00 |
| 60 | unique | discrete_ga | 49.0 | 10 | 8035219000.00 |
| 60 | unique | memetic | 49.0 | 10 | 8017029000.00 |
| 200 | raw | random | 181.0 | 10 | 7984170200.00 |
| 200 | raw | ga | 153.0 | 10 | 8035701800.00 |
| 200 | raw | pso | 178.0 | 10 | 8005392200.00 |
| 200 | raw | iwpso | 188.0 | 10 | 7976291700.00 |
| 200 | raw | tpe1 | 17.3 | 10 | 8156912900.00 |
| 200 | raw | tpe | 10.0 | 10 | 8238191900.00 |
| 200 | raw | local | 164.0 | 10 | 7982672100.00 |
| 200 | raw | discrete_ga | 167.0 | 10 | 8000650800.00 |
| 200 | raw | memetic | 160.0 | 10 | 7992772600.00 |
| 200 | unique | random | 192.0 | 10 | 7970249600.00 |
| 200 | unique | ga | 164.0 | 10 | 8001273400.00 |
| 200 | unique | pso | 188.0 | 10 | 7998512400.00 |
| 200 | unique | iwpso | 189.0 | 10 | 7972854600.00 |
| 200 | unique | tpe1 | 17.7 | 10 | 8156912900.00 |
| 200 | unique | tpe | 10.0 | 10 | 8238191900.00 |
| 200 | unique | local | 174.0 | 10 | 7982672100.00 |
| 200 | unique | discrete_ga | 168.0 | 10 | 7986001300.00 |
| 200 | unique | memetic | 168.0 | 10 | 7988705000.00 |
