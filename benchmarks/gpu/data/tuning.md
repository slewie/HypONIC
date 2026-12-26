# Matrix product tuning

Times are medians [min, max] over five seeds. IDs index the zero-based
grid in each log. Independent verification uses the median of five new
operand draws per tile. The target is within 5% of the fastest verified
tile. First hit lists median evaluations / builds / elapsed ms among hits.
Hits are retrospective. Searches ran to budget. Selected counts returned
winners reaching the target. An invalid winner counts as a miss.
Builds and failures are totals over the five searches. Selection time
includes setup, validation and search. Kernel time excludes those costs.

## Small · 16/16 eligible

Measured grid minimum 8.736 µs (tile 3), torch.mm 9.664 µs. Verified 16/16 tiles.

| Cache | Method | Calls/run | Builds | Failures | Hits | First hit | Selected | Winner IDs | Search ms | Kernel µs |
|---|---|---:|---:|---:|---:|---|---:|---|---|---|
| cold | random | 8 | 40 | 0 | 4 | 4.00 / 4.00 / 1737.25 | 2 | 15, 1, 3, 7, 7 | 3836.19 [2650.13, 4423.05] | 9.63 [8.74, 9.89] |
| cold | iwpso | 8 | 40 | 0 | 5 | 5.00 / 5.00 / 1861.69 | 0 | 9, 0, 7, 7, 7 | 3569.22 [2950.71, 3895.77] | 9.89 [9.89, 12.93] |
| cold | tpe | 8 | 40 | 0 | 5 | 2.00 / 2.00 / 706.09 | 5 | 3, 3, 3, 3, 3 | 3022.91 [2484.32, 3422.15] | 8.74 [8.74, 8.74] |
| cold | autotune | 16 | 80 | 0 | 5 | 4.00 / 4.00 / 1401.93 | 5 | 3, 3, 3, 11, 3 | 6121.52 [5770.23, 7488.83] | 8.74 [8.74, 8.96] |
| warm | random | 8 | 0 | 0 | 4 | 4.00 / 0.00 / 46.19 | 3 | 3, 11, 3, 7, 7 | 99.14 [65.49, 139.24] | 8.96 [8.74, 9.89] |
| warm | iwpso | 8 | 0 | 0 | 5 | 5.00 / 0.00 / 47.89 | 3 | 1, 1, 7, 1, 6 | 89.74 [68.30, 129.85] | 9.06 [9.06, 11.14] |
| warm | tpe | 8 | 0 | 0 | 5 | 2.00 / 0.00 / 31.38 | 5 | 3, 3, 3, 3, 3 | 101.68 [75.83, 139.70] | 8.74 [8.74, 8.74] |
| warm | autotune | 16 | 0 | 0 | 5 | 4.00 / 0.00 / 43.30 | 4 | 15, 3, 3, 3, 3 | 161.89 [128.48, 211.33] | 8.74 [8.74, 9.63] |

## Large · 70/72 eligible

Best observed 54.784 µs (tile 57), torch.mm 52.245 µs. Verified 70/70 tiles.

| Cache | Method | Calls/run | Builds | Failures | Hits | First hit | Selected | Winner IDs | Search ms | Kernel µs |
|---|---|---:|---:|---:|---:|---|---:|---|---|---|
| cold | random | 16 | 80 | 0 | 1 | 6.00 / 6.00 / 2775.90 | 1 | 42, 57, 32, 34, 38 | 7697.74 [6795.64, 10924.67] | 63.13 [54.78, 72.19] |
| cold | iwpso | 16 | 80 | 0 | 2 | 10.50 / 10.50 / 6057.70 | 0 | 8, 42, 44, 34, 35 | 8562.10 [6448.92, 10492.28] | 63.81 [59.45, 82.53] |
| cold | tpe | 16 | 80 | 0 | 2 | 12.50 / 12.50 / 6823.68 | 1 | 44, 44, 40, 40, 57 | 9160.90 [8193.40, 10125.68] | 59.45 [54.78, 59.77] |
| cold | autotune | 70 | 350 | 0 | 5 | 15.00 / 15.00 / 9088.42 | 0 | 44, 41, 20, 41, 44 | 37018.17 [35777.53, 38517.04] | 59.77 [59.45, 83.07] |
| warm | random | 16 | 0 | 0 | 1 | 6.00 / 0.00 / 141.37 | 1 | 42, 57, 43, 34, 44 | 443.24 [428.43, 555.20] | 59.97 [54.78, 63.90] |
| warm | iwpso | 16 | 0 | 0 | 2 | 10.00 / 0.00 / 262.04 | 2 | 42, 57, 56, 35, 44 | 428.98 [398.61, 434.18] | 59.45 [54.78, 63.81] |
| warm | tpe | 16 | 0 | 0 | 3 | 11.00 / 0.00 / 297.31 | 3 | 56, 57, 45, 44, 57 | 433.34 [403.47, 463.05] | 55.20 [54.78, 59.45] |
| warm | autotune | 70 | 0 | 0 | 5 | 15.00 / 0.00 / 389.16 | 5 | 56, 56, 56, 57, 57 | 1837.32 [1825.02, 1882.03] | 55.20 [54.78, 55.20] |
