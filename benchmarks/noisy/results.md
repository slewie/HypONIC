# Confirming the leaders in CPU retrieval

**Keep ordinary selection. The registered practical benefit was not established.**

Adaptive local repeated the leaders in 84/84 paths. Only one branch occurred, so the value of switching remains unresolved.

Mean savings versus ordinary local were +0.144% of the baseline bill (95% paired block bootstrap interval +0.019% to +0.291%). The practical threshold was 5%. Leaving out one block gives +0.102% to +0.171%.

Across 84 paired paths the mean difference was +2.675 ms per 1,000 requests, including +1.778 ms from search cost. The selected ID changed in 11 pairs. Adaptive cost more in 6 pairs.

![Paired benefit per block](blocks.svg)

The [paired results](pairs.csv) use 28 blocks as resampling units. Each averages three starts sharing the same measurements. Positive values favor adaptive. Conditional means by seed were 17 (-0.140%), 43 (+0.288%), 89 (+0.284%). These are checks on start sensitivity on one host.

See the [registered protocol](README.md) and [control log](evaluation/README.md) for the calibration discrepancy, order effects and scope.

## Exploratory comparisons

Retaining ID 14 costs 1858.09 ms on average, with zero search cost and zero savings. Savings include the cost of search. Counts reflect shared panels. Calls, unique IDs and times are means. Repeat work is the fraction of total search cost spent measuring repeats.

### Full budgets (20 calls, 36 for the exhaustive reference)

| Method | Rule | Paths | Calls / unique | Seen / top two / won | Confirmed | Errors / over cap | Repeat work | Work + coord (ms) | Saved (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | ordinary | 84 | 20.0 / 20.0 | 56 / 56 / 54 | 84 | 0 / 252 | 0.0% | 37.22 + 4.16 | +452.01 |
| random | fixed | 84 | 20.0 / 18.0 | 56 / 56 / 50 | 84 | 0 / 224 | 7.0% | 36.58 + 4.02 | +452.08 |
| random | adaptive | 84 | 20.0 / 18.0 | 56 / 56 / 50 | 84 | 0 / 224 | 7.0% | 36.58 + 4.01 | +452.09 |
| local | ordinary | 84 | 20.0 / 20.0 | 57 / 57 / 57 | 84 | 0 / 252 | 0.0% | 37.50 + 4.53 | +478.95 |
| local | fixed | 84 | 20.0 / 18.0 | 57 / 57 / 57 | 84 | 0 / 241 | 6.8% | 35.90 + 4.36 | +481.61 |
| local | adaptive | 84 | 20.0 / 18.0 | 57 / 57 / 57 | 84 | 0 / 241 | 6.8% | 35.90 + 4.35 | +481.62 |
| tpe | ordinary | 84 | 20.0 / 20.0 | 84 / 84 / 84 | 84 | 0 / 197 | 0.0% | 36.95 + 42.83 | +507.70 |
| tpe | fixed | 84 | 20.0 / 18.0 | 84 / 84 / 84 | 84 | 0 / 197 | 3.5% | 35.49 + 38.22 | +517.11 |
| tpe | adaptive | 84 | 20.0 / 18.0 | 84 / 84 / 84 | 84 | 0 / 197 | 3.5% | 35.49 + 38.22 | +517.12 |
| grid | ordinary | 28 | 36.0 / 36.0 | 28 / 28 / 28 | 28 | 0 / 140 | 0.0% | 68.02 + 2.81 | +516.66 |

### Affordable prefix at 55 ms

| Method | Rule | Paths | Calls / unique | Seen / top two / won | Confirmed | Errors / over cap | Repeat work | Work + coord (ms) | Saved (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | ordinary | 84 | 20.0 / 20.0 | 56 / 56 / 54 | 84 | 0 / 252 | 0.0% | 37.22 + 4.16 | +452.01 |
| random | fixed | 84 | 20.0 / 18.0 | 56 / 56 / 50 | 84 | 0 / 224 | 7.0% | 36.58 + 4.02 | +452.08 |
| random | adaptive | 84 | 20.0 / 18.0 | 56 / 56 / 50 | 84 | 0 / 224 | 7.0% | 36.58 + 4.01 | +452.09 |
| local | ordinary | 84 | 20.0 / 20.0 | 57 / 57 / 57 | 84 | 0 / 252 | 0.0% | 37.50 + 4.53 | +478.95 |
| local | fixed | 84 | 20.0 / 18.0 | 57 / 57 / 57 | 84 | 0 / 241 | 6.8% | 35.90 + 4.36 | +481.61 |
| local | adaptive | 84 | 20.0 / 18.0 | 57 / 57 / 57 | 84 | 0 / 241 | 6.8% | 35.90 + 4.35 | +481.62 |
| tpe | ordinary | 84 | 13.2 / 13.2 | 56 / 56 / 56 | 84 | 0 / 197 | 0.0% | 24.68 + 26.57 | +505.55 |
| tpe | fixed | 84 | 13.2 / 13.2 | 56 / 56 / 56 | 84 | 0 / 197 | 0.0% | 24.68 + 26.57 | +505.55 |
| tpe | adaptive | 84 | 13.2 / 13.2 | 56 / 56 / 56 | 84 | 0 / 197 | 0.0% | 24.68 + 26.57 | +505.55 |
| grid | ordinary | 28 | 25.0 / 25.0 | 0 / 0 / 0 | 28 | 0 / 28 | 0.0% | 51.78 + 1.55 | +323.56 |

### Full-budget service economics

Mean total cost includes tuning and 1,000 requests. Losses compare with keeping the baseline. Retention includes fallback. Break-even is the median of finite per-path counts. Equal or slower service has no finite break-even. Hit time is the median among hits only. See the counts above for misses.

| Method | Rule | Total (ms) | Losses | Retained / fallback | Break-even N | Hit time (ms) |
|---|---|---:|---:|---:|---:|---:|
| random | ordinary | 1406.08 | 0 | 0 / 0 | 73.0 | 25.8 |
| random | fixed | 1406.01 | 0 | 0 / 0 | 73.0 | 25.8 |
| random | adaptive | 1406.01 | 0 | 0 / 0 | 73.0 | 25.8 |
| local | ordinary | 1379.15 | 0 | 0 / 0 | 74.0 | 12.5 |
| local | fixed | 1376.48 | 0 | 0 / 0 | 70.0 | 12.5 |
| local | adaptive | 1376.47 | 0 | 0 / 0 | 70.0 | 12.5 |
| tpe | ordinary | 1350.39 | 0 | 0 / 0 | 136.5 | 44.3 |
| tpe | fixed | 1340.98 | 0 | 0 / 0 | 125.0 | 44.3 |
| tpe | adaptive | 1340.97 | 0 | 0 / 0 | 125.0 | 44.3 |
| grid | ordinary | 1341.44 | 0 | 0 / 0 | 120.5 | 64.6 |
