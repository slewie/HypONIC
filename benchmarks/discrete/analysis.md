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

Long is PG1536+24. Decode is PG128+96. Limited applies the device cap to long. TPE means batches of five, tpe1 gives immediate feedback. Random samples without replacement in both modes. Raw charges repeated calls. Unsuccessful starts stay in the hit denominator. Gap means and medians condition on a feasible checked pick. First feasible time includes the whole first successful training batch and averages only starts that found one. Total seconds sum first-pass process costs for each call and median coordinator elapsed time from three shuffled replays. Proposal ms include feedback handling through this batch. The next batch is charged on request. Confirmation is separate. IDs count distinct selected configurations.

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

### Duplicate replacements in transfer

Capped long workload, 20 unique calls and 50 starts. After the five common initial points there are 750 slots per method. Counts show how many slots were filled by uniform replacement of an unsent duplicate. TPE uses integer axes and receives feedback on the replacement. Local proposes unseen neighbors directly.

| Model | Local | TPE-5 | TPE-1 | Random |
|---|---:|---:|---:|---:|
| smol | 0 | 333 | 458 | 365 |
| qwen | 0 | 310 | 427 | 365 |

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
| long | unique | 10 | local | 47 | 50 | 2.44 / 0.00 | 16.10 (50) | 30.97 | 1.60 | 4 | 11 (35) |
| long | unique | 10 | tpe | 38 | 50 | 5.06 / 0.00 | 16.10 (50) | 31.80 | 18.56 | 5 | 11 (33) |
| long | unique | 10 | tpe1 | 35 | 50 | 7.80 / 0.00 | 3.20 (50) | 31.82 | 18.77 | 6 | 11 (32) |
| long | unique | 10 | random | 36 | 50 | 10.43 / 3.57 | 16.10 (50) | 32.05 | 1.44 | 6 | 11 (23) |
| long | unique | 20 | local | 50 | 50 | 0.00 / 0.00 | 16.10 (50) | 62.85 | 2.68 | 1 | 11 (50) |
| long | unique | 20 | tpe | 49 | 50 | 0.36 / 0.00 | 16.10 (50) | 64.29 | 53.55 | 3 | 11 (47) |
| long | unique | 20 | tpe1 | 48 | 50 | 0.65 / 0.00 | 3.20 (50) | 64.40 | 54.51 | 3 | 11 (45) |
| long | unique | 20 | random | 49 | 50 | 0.50 / 0.00 | 16.10 (50) | 64.56 | 2.37 | 3 | 11 (45) |
| long | raw | 10 | local | 47 | 50 | 2.44 / 0.00 | 16.10 (50) | 30.97 | 1.59 | 4 | 11 (35) |
| long | raw | 10 | tpe | 35 | 50 | 7.80 / 0.00 | 16.10 (50) | 31.55 | 18.39 | 5 | 11 (30) |
| long | raw | 10 | tpe1 | 35 | 50 | 7.24 / 0.00 | 3.20 (50) | 31.28 | 18.53 | 5 | 11 (33) |
| long | raw | 10 | random | 36 | 50 | 10.43 / 3.57 | 16.10 (50) | 32.05 | 1.44 | 6 | 11 (23) |
| long | raw | 20 | local | 50 | 50 | 0.00 / 0.00 | 16.10 (50) | 62.85 | 2.67 | 1 | 11 (50) |
| long | raw | 20 | tpe | 49 | 50 | 0.43 / 0.00 | 16.10 (50) | 61.88 | 51.75 | 3 | 11 (46) |
| long | raw | 20 | tpe1 | 49 | 50 | 0.43 / 0.00 | 3.20 (50) | 60.93 | 52.27 | 3 | 11 (46) |
| long | raw | 20 | random | 49 | 50 | 0.50 / 0.00 | 16.10 (50) | 64.56 | 2.37 | 3 | 11 (45) |
| decode | unique | 10 | local | 13 | 50 | 4.46 / 5.86 | 16.10 (50) | 31.10 | 1.58 | 4 | 23 (37) |
| decode | unique | 10 | tpe | 37 | 50 | 2.04 / 0.57 | 16.10 (50) | 31.90 | 18.72 | 6 | 11 (23) |
| decode | unique | 10 | tpe1 | 34 | 50 | 2.21 / 0.57 | 3.20 (50) | 31.83 | 18.50 | 4 | 11 (18) |
| decode | unique | 10 | random | 25 | 50 | 3.39 / 4.96 | 16.10 (50) | 32.05 | 1.44 | 7 | 23 (24) |
| decode | unique | 20 | local | 0 | 50 | 5.86 / 5.86 | 16.10 (50) | 63.40 | 2.66 | 1 | 23 (50) |
| decode | unique | 20 | tpe | 10 | 50 | 4.80 / 5.86 | 16.10 (50) | 64.47 | 53.93 | 3 | 23 (40) |
| decode | unique | 20 | tpe1 | 12 | 50 | 4.58 / 5.86 | 3.20 (50) | 64.57 | 53.99 | 3 | 23 (38) |
| decode | unique | 20 | random | 10 | 50 | 4.80 / 5.86 | 16.10 (50) | 64.56 | 2.38 | 3 | 23 (40) |
| decode | raw | 10 | local | 13 | 50 | 4.46 / 5.86 | 16.10 (50) | 31.10 | 1.59 | 4 | 23 (37) |
| decode | raw | 10 | tpe | 40 | 50 | 1.71 / 0.57 | 16.10 (50) | 31.64 | 18.26 | 5 | 11 (23) |
| decode | raw | 10 | tpe1 | 39 | 50 | 1.74 / 0.57 | 3.20 (50) | 31.42 | 18.38 | 5 | 11 (21) |
| decode | raw | 10 | random | 25 | 50 | 3.39 / 4.96 | 16.10 (50) | 32.05 | 1.43 | 7 | 23 (24) |
| decode | raw | 20 | local | 0 | 50 | 5.86 / 5.86 | 16.10 (50) | 63.40 | 2.67 | 1 | 23 (50) |
| decode | raw | 20 | tpe | 16 | 50 | 4.14 / 5.86 | 16.10 (50) | 62.41 | 51.64 | 3 | 23 (34) |
| decode | raw | 20 | tpe1 | 24 | 50 | 3.27 / 5.86 | 3.20 (50) | 61.91 | 51.97 | 3 | 23 (26) |
| decode | raw | 20 | random | 10 | 50 | 4.80 / 5.86 | 16.10 (50) | 64.56 | 2.37 | 3 | 23 (40) |
| limited | unique | 10 | local | 37 | 50 | 5.66 / 0.00 | 16.10 (50) | 31.43 | 1.68 | 4 | 9 (36) |
| limited | unique | 10 | tpe | 36 | 50 | 6.36 / 0.00 | 16.10 (50) | 31.98 | 18.57 | 5 | 9 (26) |
| limited | unique | 10 | tpe1 | 38 | 50 | 5.58 / 1.27 | 4.36 (50) | 32.05 | 18.76 | 5 | 9 (25) |
| limited | unique | 10 | random | 34 | 50 | 8.58 / 2.53 | 16.10 (50) | 32.05 | 1.52 | 6 | 9 (19) |
| limited | unique | 20 | local | 50 | 50 | 0.00 / 0.00 | 16.10 (50) | 64.02 | 2.84 | 1 | 9 (50) |
| limited | unique | 20 | tpe | 50 | 50 | 0.20 / 0.00 | 16.10 (50) | 64.75 | 53.80 | 2 | 9 (46) |
| limited | unique | 20 | tpe1 | 50 | 50 | 0.00 / 0.00 | 4.36 (50) | 64.72 | 54.71 | 1 | 9 (50) |
| limited | unique | 20 | random | 50 | 50 | 0.35 / 0.00 | 16.10 (50) | 64.56 | 2.54 | 2 | 9 (43) |
| limited | raw | 10 | local | 37 | 50 | 5.66 / 0.00 | 16.10 (50) | 31.43 | 1.66 | 4 | 9 (36) |
| limited | raw | 10 | tpe | 37 | 50 | 6.36 / 0.00 | 16.10 (50) | 31.92 | 18.51 | 6 | 9 (27) |
| limited | raw | 10 | tpe1 | 38 | 50 | 5.93 / 0.00 | 4.36 (50) | 31.92 | 18.39 | 6 | 9 (26) |
| limited | raw | 10 | random | 34 | 50 | 8.58 / 2.53 | 16.10 (50) | 32.05 | 1.54 | 6 | 9 (19) |
| limited | raw | 20 | local | 50 | 50 | 0.00 / 0.00 | 16.10 (50) | 64.02 | 2.81 | 1 | 9 (50) |
| limited | raw | 20 | tpe | 50 | 50 | 0.15 / 0.00 | 16.10 (50) | 63.61 | 52.37 | 2 | 9 (47) |
| limited | raw | 20 | tpe1 | 49 | 50 | 0.61 / 0.00 | 4.36 (50) | 63.30 | 52.02 | 3 | 9 (45) |
| limited | raw | 20 | random | 50 | 50 | 0.35 / 0.00 | 16.10 (50) | 64.56 | 2.56 | 2 | 9 (43) |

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
| long | unique | 10 | local | 49 | 50 | 0.47 / 0.22 | 27.92 (50) | 54.40 | 1.61 | 3 | 11 (29) |
| long | unique | 10 | tpe | 38 | 50 | 4.68 / 0.22 | 27.92 (50) | 55.26 | 18.50 | 6 | 11 (32) |
| long | unique | 10 | tpe1 | 37 | 50 | 5.09 / 0.22 | 5.68 (50) | 55.36 | 18.69 | 6 | 11 (31) |
| long | unique | 10 | random | 36 | 50 | 5.93 / 0.22 | 27.92 (50) | 55.69 | 1.42 | 7 | 11 (23) |
| long | unique | 20 | local | 50 | 50 | 0.22 / 0.22 | 27.92 (50) | 109.09 | 2.68 | 1 | 11 (50) |
| long | unique | 20 | tpe | 50 | 50 | 0.20 / 0.22 | 27.92 (50) | 111.51 | 53.11 | 2 | 11 (47) |
| long | unique | 20 | tpe1 | 49 | 50 | 0.54 / 0.22 | 5.68 (50) | 111.23 | 53.99 | 3 | 11 (46) |
| long | unique | 20 | random | 49 | 50 | 0.54 / 0.22 | 27.92 (50) | 111.88 | 2.36 | 3 | 11 (45) |
| long | raw | 10 | local | 49 | 50 | 0.47 / 0.22 | 27.92 (50) | 54.40 | 1.58 | 3 | 11 (29) |
| long | raw | 10 | tpe | 34 | 50 | 6.38 / 0.22 | 27.92 (50) | 55.00 | 18.44 | 7 | 11 (29) |
| long | raw | 10 | tpe1 | 32 | 50 | 7.03 / 0.22 | 5.68 (50) | 54.97 | 18.50 | 6 | 11 (26) |
| long | raw | 10 | random | 36 | 50 | 5.93 / 0.22 | 27.92 (50) | 55.69 | 1.43 | 7 | 11 (23) |
| long | raw | 20 | local | 50 | 50 | 0.22 / 0.22 | 27.92 (50) | 109.09 | 2.66 | 1 | 11 (50) |
| long | raw | 20 | tpe | 50 | 50 | 0.19 / 0.22 | 27.92 (50) | 108.61 | 52.07 | 2 | 11 (45) |
| long | raw | 20 | tpe1 | 48 | 50 | 0.87 / 0.22 | 5.68 (50) | 107.55 | 52.12 | 3 | 11 (43) |
| long | raw | 20 | random | 49 | 50 | 0.54 / 0.22 | 27.92 (50) | 111.88 | 2.36 | 3 | 11 (45) |
| decode | unique | 10 | local | 50 | 50 | 1.75 / 1.67 | 27.92 (50) | 54.28 | 1.60 | 5 | 11 (30) |
| decode | unique | 10 | tpe | 43 | 50 | 2.28 / 1.67 | 27.92 (50) | 55.36 | 18.46 | 6 | 11 (30) |
| decode | unique | 10 | tpe1 | 44 | 50 | 2.26 / 1.67 | 5.68 (50) | 55.36 | 18.55 | 5 | 11 (29) |
| decode | unique | 10 | random | 41 | 50 | 2.47 / 1.93 | 27.92 (50) | 55.69 | 1.44 | 7 | 11 (23) |
| decode | unique | 20 | local | 50 | 50 | 1.67 / 1.67 | 27.92 (50) | 108.98 | 2.67 | 1 | 11 (50) |
| decode | unique | 20 | tpe | 50 | 50 | 1.68 / 1.67 | 27.92 (50) | 111.33 | 53.05 | 2 | 11 (47) |
| decode | unique | 20 | tpe1 | 50 | 50 | 1.69 / 1.67 | 5.68 (50) | 111.07 | 53.86 | 2 | 11 (45) |
| decode | unique | 20 | random | 48 | 50 | 1.84 / 1.67 | 27.92 (50) | 111.88 | 2.38 | 3 | 11 (45) |
| decode | raw | 10 | local | 50 | 50 | 1.75 / 1.67 | 27.92 (50) | 54.28 | 1.58 | 5 | 11 (30) |
| decode | raw | 10 | tpe | 43 | 50 | 2.30 / 1.67 | 27.92 (50) | 54.93 | 18.26 | 6 | 11 (29) |
| decode | raw | 10 | tpe1 | 44 | 50 | 2.30 / 1.67 | 5.68 (50) | 54.91 | 18.43 | 5 | 11 (29) |
| decode | raw | 10 | random | 41 | 50 | 2.47 / 1.93 | 27.92 (50) | 55.69 | 1.43 | 7 | 11 (23) |
| decode | raw | 20 | local | 50 | 50 | 1.67 / 1.67 | 27.92 (50) | 108.98 | 2.67 | 1 | 11 (50) |
| decode | raw | 20 | tpe | 49 | 50 | 1.76 / 1.67 | 27.92 (50) | 108.32 | 51.40 | 3 | 11 (46) |
| decode | raw | 20 | tpe1 | 49 | 50 | 1.78 / 1.67 | 5.68 (50) | 107.23 | 51.94 | 3 | 11 (42) |
| decode | raw | 20 | random | 48 | 50 | 1.84 / 1.67 | 27.92 (50) | 111.88 | 2.37 | 3 | 11 (45) |
| limited | unique | 10 | local | 47 | 50 | 1.51 / 0.14 | 27.92 (50) | 54.83 | 1.68 | 4 | 21 (29) |
| limited | unique | 10 | tpe | 40 | 50 | 3.56 / 0.14 | 27.92 (50) | 55.54 | 18.31 | 6 | 21 (25) |
| limited | unique | 10 | tpe1 | 44 | 50 | 2.40 / 0.14 | 7.64 (50) | 55.40 | 18.63 | 5 | 21 (30) |
| limited | unique | 10 | random | 38 | 50 | 4.82 / 0.14 | 27.92 (50) | 55.69 | 1.50 | 6 | 21 (24) |
| limited | unique | 20 | local | 50 | 50 | 0.14 / 0.14 | 27.92 (50) | 110.29 | 2.84 | 1 | 21 (50) |
| limited | unique | 20 | tpe | 50 | 50 | 0.33 / 0.14 | 27.92 (50) | 111.70 | 52.79 | 2 | 21 (46) |
| limited | unique | 20 | tpe1 | 50 | 50 | 0.33 / 0.14 | 7.64 (50) | 111.62 | 54.19 | 2 | 21 (46) |
| limited | unique | 20 | random | 49 | 50 | 0.52 / 0.14 | 27.92 (50) | 111.88 | 2.52 | 3 | 21 (46) |
| limited | raw | 10 | local | 47 | 50 | 1.51 / 0.14 | 27.92 (50) | 54.83 | 1.67 | 4 | 21 (29) |
| limited | raw | 10 | tpe | 42 | 50 | 3.16 / 0.14 | 27.92 (50) | 55.32 | 18.30 | 7 | 21 (28) |
| limited | raw | 10 | tpe1 | 43 | 50 | 2.67 / 0.14 | 7.64 (50) | 55.18 | 18.40 | 6 | 21 (31) |
| limited | raw | 10 | random | 38 | 50 | 4.82 / 0.14 | 27.92 (50) | 55.69 | 1.54 | 6 | 21 (24) |
| limited | raw | 20 | local | 50 | 50 | 0.14 / 0.14 | 27.92 (50) | 110.29 | 2.83 | 1 | 21 (50) |
| limited | raw | 20 | tpe | 50 | 50 | 0.33 / 0.14 | 27.92 (50) | 109.15 | 51.53 | 2 | 21 (46) |
| limited | raw | 20 | tpe1 | 49 | 50 | 0.43 / 0.14 | 7.64 (50) | 109.00 | 51.94 | 3 | 21 (48) |
| limited | raw | 20 | random | 49 | 50 | 0.52 / 0.14 | 27.92 (50) | 111.88 | 2.56 | 3 | 21 (46) |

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

Exploratory changes on the original M6 training and scoring passes. Each cell gives the change in hits out of ten common seeds, in short / long / capped order. All rows except duplicate control use the unique setting. Fixed uses a 30,000 ms penalty. Balanced supplies an external start. Uniform filling is the random control. Differences across these dependent rows do not add.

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

### Where the proposals came from

First training direction, unique mode, ten starts. Each row has 50 initial slots and 150 later slots. Start replacements are part of the 50. The next five columns partition the 150. Rejected genetic draws are internal attempts and incur no objective calls. External swaps replace a decoded duplicate. Fallback samples an unused point when an operator runs out of proposals.

| Task | Policy | Start swaps | Neighbors | Children | Fallback | External swaps | Other draws | Rejected draws | Hits / 10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short | local | 0 | 150 | 0 | 0 | 0 | 0 | 0 | 10 |
| short | discrete_ga | 0 | 0 | 149 | 1 | 0 | 0 | 246 | 9 |
| short | memetic | 0 | 74 | 76 | 0 | 0 | 0 | 271 | 10 |
| short | no_cross | 0 | 0 | 147 | 3 | 0 | 0 | 308 | 10 |
| short | no_mutation | 0 | 0 | 75 | 75 | 0 | 0 | 924 | 8 |
| short | uniform | 0 | 0 | 0 | 0 | 61 | 89 | 0 | 7 |
| short | balanced | 2 | 150 | 0 | 0 | 0 | 0 | 0 | 10 |
| short | startup | 0 | 150 | 0 | 0 | 0 | 0 | 0 | 10 |
| long | local | 0 | 150 | 0 | 0 | 0 | 0 | 0 | 10 |
| long | discrete_ga | 0 | 0 | 150 | 0 | 0 | 0 | 112 | 10 |
| long | memetic | 0 | 60 | 90 | 0 | 0 | 0 | 117 | 10 |
| long | no_cross | 0 | 0 | 150 | 0 | 0 | 0 | 143 | 10 |
| long | no_mutation | 0 | 0 | 79 | 71 | 0 | 0 | 888 | 10 |
| long | uniform | 0 | 0 | 0 | 0 | 37 | 113 | 0 | 9 |
| long | balanced | 0 | 150 | 0 | 0 | 0 | 0 | 0 | 10 |
| long | startup | 0 | 150 | 0 | 0 | 0 | 0 | 0 | 10 |
| limited | local | 0 | 150 | 0 | 0 | 0 | 0 | 0 | 8 |
| limited | discrete_ga | 0 | 0 | 150 | 0 | 0 | 0 | 148 | 8 |
| limited | memetic | 0 | 60 | 90 | 0 | 0 | 0 | 82 | 6 |
| limited | no_cross | 0 | 0 | 150 | 0 | 0 | 0 | 188 | 8 |
| limited | no_mutation | 0 | 0 | 104 | 46 | 0 | 0 | 774 | 7 |
| limited | uniform | 0 | 0 | 0 | 0 | 37 | 113 | 0 | 6 |
| limited | balanced | 0 | 150 | 0 | 0 | 0 | 0 | 0 | 7 |
| limited | startup | 0 | 150 | 0 | 0 | 0 | 0 | 0 | 7 |

Balanced uses externally supplied starts (seed + 3107). Startup runs the public `startup="balanced"` option (seed + 4100). The first batches differed in 30 of 30 comparisons. The public option also advances the random stream for later moves. Uniform reuses the Random path. Operator effects include changes to rejection and fallback behavior. They cannot isolate the benefit of a single accepted child.

## Matched time on validation

Exploratory RouterBench quality-floor comparison. Each call is priced by the corresponding policy's elapsed increment in the exhaustive validation sweep, plus recorded search overhead. Common wall budgets of 10, 50 and 200 ms apply to all seeds, modes and methods. Each trajectory is capped at 200 calls. Incomplete batches cannot select a winner. A zero-call prefix counts as unsuccessful. Differences of microseconds are machine-dependent.

| Time ms | Mode | Method | Mean completed | Feasible / 10 | Mean feasible cost (nanodollars) |
|---:|---|---|---:|---:|---:|
| 10 | raw | random | 60.0 | 10 | 8013434400.00 |
| 10 | raw | ga | 50.0 | 10 | 8119493800.00 |
| 10 | raw | pso | 50.0 | 10 | 8127464400.00 |
| 10 | raw | iwpso | 50.0 | 10 | 8051656100.00 |
| 10 | raw | tpe1 | 11.9 | 10 | 8201674100.00 |
| 10 | raw | tpe | 10.0 | 10 | 8238191900.00 |
| 10 | raw | local | 50.0 | 10 | 8043524500.00 |
| 10 | raw | discrete_ga | 50.0 | 10 | 8033372200.00 |
| 10 | raw | memetic | 50.0 | 10 | 8021267300.00 |
| 10 | unique | random | 60.0 | 10 | 8013434400.00 |
| 10 | unique | ga | 50.0 | 10 | 8073205600.00 |
| 10 | unique | pso | 50.0 | 10 | 8061640200.00 |
| 10 | unique | iwpso | 50.0 | 10 | 8021205000.00 |
| 10 | unique | tpe1 | 11.8 | 10 | 8201674100.00 |
| 10 | unique | tpe | 10.0 | 10 | 8238191900.00 |
| 10 | unique | local | 50.0 | 10 | 8043524500.00 |
| 10 | unique | discrete_ga | 50.0 | 10 | 8035219000.00 |
| 10 | unique | memetic | 50.0 | 10 | 8017029000.00 |
| 50 | raw | random | 200.0 | 10 | 7970249600.00 |
| 50 | raw | ga | 200.0 | 10 | 8028593700.00 |
| 50 | raw | pso | 200.0 | 10 | 7991471600.00 |
| 50 | raw | iwpso | 200.0 | 10 | 7976291700.00 |
| 50 | raw | tpe1 | 24.7 | 10 | 8092758900.00 |
| 50 | raw | tpe | 20.0 | 10 | 8169782400.00 |
| 50 | raw | local | 200.0 | 10 | 7977825400.00 |
| 50 | raw | discrete_ga | 200.0 | 10 | 8000650800.00 |
| 50 | raw | memetic | 200.0 | 10 | 7992772600.00 |
| 50 | unique | random | 200.0 | 10 | 7970249600.00 |
| 50 | unique | ga | 200.0 | 10 | 7979882600.00 |
| 50 | unique | pso | 200.0 | 10 | 7998512400.00 |
| 50 | unique | iwpso | 200.0 | 10 | 7972854600.00 |
| 50 | unique | tpe1 | 24.8 | 10 | 8096060700.00 |
| 50 | unique | tpe | 20.0 | 10 | 8169782400.00 |
| 50 | unique | local | 200.0 | 10 | 7977825400.00 |
| 50 | unique | discrete_ga | 200.0 | 10 | 7983185200.00 |
| 50 | unique | memetic | 200.0 | 10 | 7988705000.00 |
| 200 | raw | random | 200.0 | 10 | 7970249600.00 |
| 200 | raw | ga | 200.0 | 10 | 8028593700.00 |
| 200 | raw | pso | 200.0 | 10 | 7991471600.00 |
| 200 | raw | iwpso | 200.0 | 10 | 7976291700.00 |
| 200 | raw | tpe1 | 70.0 | 10 | 7987324100.00 |
| 200 | raw | tpe | 66.0 | 10 | 8006485400.00 |
| 200 | raw | local | 200.0 | 10 | 7977825400.00 |
| 200 | raw | discrete_ga | 200.0 | 10 | 8000650800.00 |
| 200 | raw | memetic | 200.0 | 10 | 7992772600.00 |
| 200 | unique | random | 200.0 | 10 | 7970249600.00 |
| 200 | unique | ga | 200.0 | 10 | 7979882600.00 |
| 200 | unique | pso | 200.0 | 10 | 7998512400.00 |
| 200 | unique | iwpso | 200.0 | 10 | 7972854600.00 |
| 200 | unique | tpe1 | 69.9 | 10 | 7984200100.00 |
| 200 | unique | tpe | 66.0 | 10 | 8011020400.00 |
| 200 | unique | local | 200.0 | 10 | 7977825400.00 |
| 200 | unique | discrete_ga | 200.0 | 10 | 7983185200.00 |
| 200 | unique | memetic | 200.0 | 10 | 7988705000.00 |
