# Sensitivity at 20 calls

Qwen2.5-0.5B-Instruct Q4_K_M · NVIDIA GeForce RTX 4060 Laptop GPU · llama.cpp b13368 · CUDA

Exploratory analysis on the same two measured passes, 50 starts per row. Hit counts include every start. Gaps are mean percentages above the lowest eligible time on the scoring pass, among eligible picks.
The reverse run trains on pass two and scores on pass one. It reuses the same measurements.
TPE-1 gets immediate feedback. Other adaptive methods get batches of five. TPE-5 common starts with the exact five proposals of GA, PSO and IWPSO, including duplicates. All five count.

| Task | Method | Eligible | Within 5% | Gap % | Reverse eligible | Reverse within 5% | Reverse gap % |
|---|---|---:|---:|---:|---:|---:|---:|
| short | random | 50 | 35 | 2.93 | 50 | 50 | 1.87 |
| short | tpe1 | 50 | 44 | 1.60 | 50 | 49 | 1.97 |
| short | tpe5 | 50 | 44 | 1.59 | 50 | 50 | 1.72 |
| short | ga | 50 | 34 | 3.32 | 50 | 44 | 2.90 |
| short | pso | 50 | 35 | 3.51 | 50 | 42 | 3.55 |
| short | iwpso | 50 | 34 | 4.09 | 50 | 41 | 3.97 |
| short | tpe5-common | 50 | 46 | 1.29 | — | — | — |
| long | random | 50 | 46 | 3.47 | 50 | 37 | 4.78 |
| long | tpe1 | 50 | 50 | 1.83 | 50 | 47 | 0.68 |
| long | tpe5 | 50 | 50 | 1.27 | 50 | 48 | 1.69 |
| long | ga | 50 | 46 | 3.95 | 50 | 42 | 4.91 |
| long | pso | 50 | 41 | 7.34 | 50 | 34 | 9.53 |
| long | iwpso | 50 | 39 | 9.36 | 50 | 33 | 10.50 |
| long | tpe5-common | 50 | 50 | 1.41 | — | — | — |
| limited | random | 50 | 28 | 6.52 | 50 | 31 | 6.58 |
| limited | tpe1 | 50 | 31 | 5.16 | 50 | 34 | 5.76 |
| limited | tpe5 | 50 | 30 | 5.32 | 50 | 38 | 4.16 |
| limited | ga | 50 | 17 | 17.20 | 50 | 20 | 16.26 |
| limited | pso | 50 | 15 | 23.94 | 50 | 15 | 22.68 |
| limited | iwpso | 50 | 17 | 23.43 | 50 | 20 | 23.52 |
| limited | tpe5-common | 50 | 28 | 7.73 | — | — | — |

## Common starts

Difference in gap, method minus TPE-5 common, in percentage points on pass two. Positive values favor TPE. Intervals are descriptive 95% percentile intervals over 20,000 paired resamples of jointly eligible starts (seed 202612). They exclude variation from collecting new tables and are unadjusted for multiple comparisons.

| Task | Method | Pairs | Mean difference [interval] |
|---|---|---:|---:|
| short | ga | 50 | +2.03 [+0.76, +3.36] |
| short | pso | 50 | +2.22 [+0.83, +3.82] |
| short | iwpso | 50 | +2.79 [+1.21, +4.60] |
| long | ga | 50 | +2.54 [+0.97, +4.40] |
| long | pso | 50 | +5.93 [+2.67, +9.97] |
| long | iwpso | 50 | +7.95 [+3.71, +13.06] |
| limited | ga | 50 | +9.46 [+4.49, +14.76] |
| limited | pso | 50 | +16.21 [+7.86, +25.23] |
| limited | iwpso | 50 | +15.70 [+7.17, +24.74] |

## Short grid size

Both searches use 20 calls per start. Each scores against its own second-pass minimum. The 48-point search adds 256/64 and 320/256 effective batch pairs. This changes the pair index encoding as well as the reference. Both grids reuse the same two passes.

| Points | First minimum ID (ms) | Second minimum ID (ms) |
|---:|---:|---:|
| 32 | 31 (189.27) | 27 (189.58) |
| 48 | 31 (189.27) | 28 (189.24) |

| Method | 32 eligible | Within 5% | Gap % | 48 eligible | Within 5% | Gap % |
|---|---:|---:|---:|---:|---:|---:|
| random | 50 | 35 | 2.93 | 50 | 35 | 3.08 |
| tpe1 | 50 | 44 | 1.60 | 50 | 45 | 1.59 |
| tpe5 | 50 | 44 | 1.59 | 50 | 47 | 1.27 |
| ga | 50 | 34 | 3.32 | 50 | 40 | 2.51 |
| pso | 50 | 35 | 3.51 | 50 | 37 | 3.27 |
| iwpso | 50 | 34 | 4.09 | 50 | 37 | 3.68 |

## Selection frequencies

Multiple searches choosing the same ID share one scoring observation. Counts cover the forward run only.

| Task | Method | Distinct IDs | ID × starts |
|---|---|---:|---|
| short | random | 5 | 31 × 25, 59 × 15, 27 × 8, 25 × 1, 63 × 1 |
| short | tpe1 | 3 | 31 × 43, 59 × 6, 63 × 1 |
| short | tpe5 | 3 | 31 × 43, 59 × 6, 27 × 1 |
| short | ga | 6 | 31 × 29, 59 × 12, 56 × 4, 27 × 2, 63 × 2, 25 × 1 |
| short | pso | 9 | 31 × 25, 59 × 9, 63 × 6, 27 × 3, 56 × 3, 25 × 1, 24 × 1, 41 × 1, 51 × 1 |
| short | iwpso | 9 | 31 × 25, 59 × 9, 63 × 4, 27 × 3, 56 × 3, 25 × 2, 41 × 2, 24 × 1, 51 × 1 |
| short | tpe5-common | 3 | 31 × 45, 59 × 4, 27 × 1 |
| long | random | 8 | 29 × 18, 63 × 7, 30 × 7, 61 × 6, 62 × 6, 47 × 3, 31 × 2, 14 × 1 |
| long | tpe1 | 4 | 29 × 26, 62 × 9, 63 × 8, 30 × 7 |
| long | tpe5 | 5 | 29 × 23, 30 × 15, 63 × 5, 62 × 5, 31 × 2 |
| long | ga | 9 | 63 × 17, 29 × 13, 62 × 6, 30 × 6, 31 × 3, 47 × 2, 61 × 1, 13 × 1, 59 × 1 |
| long | pso | 13 | 63 × 18, 30 × 9, 31 × 5, 29 × 5, 61 × 3, 47 × 3, 60 × 1, 27 × 1, 62 × 1, 14 × 1, 43 × 1, 25 × 1, 59 × 1 |
| long | iwpso | 14 | 63 × 11, 30 × 10, 29 × 7, 62 × 6, 61 × 3, 47 × 3, 31 × 2, 27 × 2, 60 × 1, 37 × 1, 14 × 1, 43 × 1, 25 × 1, 59 × 1 |
| long | tpe5-common | 4 | 29 × 27, 30 × 12, 62 × 7, 63 × 4 |
| limited | random | 8 | 59 × 15, 27 × 15, 60 × 7, 28 × 6, 43 × 4, 11 × 1, 57 × 1, 12 × 1 |
| limited | tpe1 | 8 | 27 × 16, 59 × 14, 28 × 8, 60 × 7, 43 × 2, 11 × 1, 25 × 1, 12 × 1 |
| limited | tpe5 | 7 | 27 × 21, 59 × 14, 28 × 6, 60 × 3, 43 × 3, 12 × 2, 44 × 1 |
| limited | ga | 12 | 59 × 10, 27 × 8, 43 × 8, 28 × 5, 11 × 4, 60 × 4, 12 × 2, 24 × 2, 57 × 2, 44 × 2, 25 × 2, 56 × 1 |
| limited | pso | 14 | 59 × 8, 12 × 6, 27 × 6, 60 × 5, 43 × 5, 11 × 4, 25 × 4, 28 × 4, 48 × 2, 49 × 2, 26 × 1, 57 × 1, 56 × 1, 44 × 1 |
| limited | iwpso | 16 | 27 × 10, 59 × 9, 28 × 5, 12 × 4, 43 × 4, 11 × 3, 25 × 2, 49 × 2, 60 × 2, 24 × 2, 57 × 2, 17 × 1, 56 × 1, 16 × 1, 48 × 1, 44 × 1 |
| limited | tpe5-common | 8 | 27 × 19, 59 × 12, 43 × 5, 60 × 5, 28 × 4, 12 × 2, 11 × 2, 57 × 1 |

## Measurement variation

Only the union of the original seed-0 picks and default (−1) was checked live. Uses count selections across all starts of the original six methods. Fresh numbers are median [min, max] of three process medians. A dash indicates a failed cap. The default on pass two uses nine controls. These checks do not replace any scoring observations.

| Task | ID | Uses | Pass two ms | Fresh ms |
|---|---:|---:|---:|
| short | -1 | 0 | 190.95 | 190.45 [189.67, 193.55] |
| short | 27 | 17 | 189.58 | 190.63 [190.61, 194.21] |
| short | 31 | 190 | 190.91 | 191.75 [190.69, 192.69] |
| short | 59 | 57 | 205.24 | 189.98 [189.66, 193.95] |
| short | 63 | 14 | 190.21 | 196.74 [189.35, 203.24] |
| long | -1 | 0 | 141.44 | 140.74 [137.14, 147.35] |
| long | 12 | 0 | 202.77 | 200.11 [198.00, 204.58] |
| long | 27 | 3 | 164.10 | 166.58 [164.36, 166.63] |
| long | 29 | 92 | 136.10 | 135.79 [135.63, 136.16] |
| long | 31 | 14 | 136.47 | 137.51 [136.46, 141.66] |
| long | 59 | 3 | 174.64 | 165.32 [163.45, 166.95] |
| long | 62 | 33 | 140.80 | 139.08 [138.58, 139.26] |
| long | 63 | 66 | 139.16 | 141.56 [141.50, 144.08] |
| limited | -1 | 0 | — | — |
| limited | 12 | 16 | 202.77 | 200.11 [198.00, 204.58] |
| limited | 27 | 76 | 164.10 | 166.58 [164.36, 166.63] |
| limited | 29 | 0 | — | — |
| limited | 31 | 0 | — | — |
| limited | 59 | 70 | 174.64 | 165.32 [163.45, 166.95] |
| limited | 62 | 0 | — | — |
| limited | 63 | 0 | — | — |
