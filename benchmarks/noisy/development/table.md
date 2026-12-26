Retaining ID 14 costs 1865.30 ms on average, with zero search cost and zero savings. Savings include the cost of search. Counts reflect shared panels. Calls, unique IDs and times are means. Repeat work is the fraction of total search cost spent measuring repeats.

### Full budgets (20 calls, 36 for the exhaustive reference)

| Method | Rule | Paths | Calls / unique | Seen / top two / won | Confirmed | Errors / over cap | Repeat work | Work + coord (ms) | Saved (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | ordinary | 6 | 20.0 / 20.0 | 4 / 4 / 4 | 6 | 0 / 18 | 0.0% | 37.01 + 4.16 | +463.82 |
| random | fixed | 6 | 20.0 / 18.0 | 4 / 4 / 4 | 6 | 0 / 16 | 6.9% | 36.33 + 4.03 | +464.62 |
| random | adaptive | 6 | 20.0 / 18.0 | 4 / 4 / 4 | 6 | 0 / 16 | 6.9% | 36.33 + 4.03 | +464.63 |
| local | ordinary | 6 | 20.0 / 20.0 | 4 / 4 / 4 | 6 | 0 / 18 | 0.0% | 37.27 + 4.32 | +479.97 |
| local | fixed | 6 | 20.0 / 18.0 | 4 / 4 / 4 | 6 | 0 / 16 | 6.8% | 35.77 + 4.15 | +484.91 |
| local | adaptive | 6 | 20.0 / 18.0 | 4 / 4 / 4 | 6 | 0 / 16 | 6.8% | 35.77 + 4.15 | +484.92 |
| tpe | ordinary | 6 | 20.0 / 20.0 | 6 / 6 / 6 | 6 | 0 / 14 | 0.0% | 36.71 + 42.20 | +508.10 |
| tpe | fixed | 6 | 20.0 / 18.0 | 6 / 6 / 6 | 6 | 0 / 14 | 3.5% | 35.27 + 37.69 | +518.94 |
| tpe | adaptive | 6 | 20.0 / 18.0 | 6 / 6 / 6 | 6 | 0 / 14 | 3.5% | 35.27 + 37.68 | +518.95 |
| grid | ordinary | 2 | 36.0 / 36.0 | 2 / 2 / 2 | 2 | 0 / 10 | 0.0% | 67.62 + 2.75 | +516.62 |

### Affordable prefix at 55 ms

| Method | Rule | Paths | Calls / unique | Seen / top two / won | Confirmed | Errors / over cap | Repeat work | Work + coord (ms) | Saved (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | ordinary | 6 | 20.0 / 20.0 | 4 / 4 / 4 | 6 | 0 / 18 | 0.0% | 37.01 + 4.16 | +463.82 |
| random | fixed | 6 | 20.0 / 18.0 | 4 / 4 / 4 | 6 | 0 / 16 | 6.9% | 36.33 + 4.03 | +464.62 |
| random | adaptive | 6 | 20.0 / 18.0 | 4 / 4 / 4 | 6 | 0 / 16 | 6.9% | 36.33 + 4.03 | +464.63 |
| local | ordinary | 6 | 20.0 / 20.0 | 4 / 4 / 4 | 6 | 0 / 18 | 0.0% | 37.27 + 4.32 | +479.97 |
| local | fixed | 6 | 20.0 / 18.0 | 4 / 4 / 4 | 6 | 0 / 16 | 6.8% | 35.77 + 4.15 | +484.91 |
| local | adaptive | 6 | 20.0 / 18.0 | 4 / 4 / 4 | 6 | 0 / 16 | 6.8% | 35.77 + 4.15 | +484.92 |
| tpe | ordinary | 6 | 13.3 / 13.3 | 4 / 4 / 4 | 6 | 0 / 14 | 0.0% | 24.86 + 26.68 | +507.76 |
| tpe | fixed | 6 | 13.3 / 13.3 | 4 / 4 / 4 | 6 | 0 / 14 | 0.0% | 24.86 + 26.68 | +507.76 |
| tpe | adaptive | 6 | 13.3 / 13.3 | 4 / 4 / 4 | 6 | 0 / 14 | 0.0% | 24.86 + 26.68 | +507.76 |
| grid | ordinary | 2 | 26.0 / 26.0 | 0 / 0 / 0 | 2 | 0 / 2 | 0.0% | 53.05 + 1.62 | +330.33 |
