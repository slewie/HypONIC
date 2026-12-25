# Transfer without retuning

Qwen2.5-0.5B-Instruct Q4_K_M · RTX 4060 Laptop GPU · llama.cpp b13368 · CUDA 12.4

[Protocol](README.md) · [Short results and setting IDs](results.md) · [Long observations](transfer.csv)

After 20 calls, keep every selected configuration, including failed confirmations.
The default is measured again. PP1024 and TG128 are independent tests.
Each cell shows median [min, max] of three process medians, in tokens/s.
Memory shows the highest observed MiB across those processes.

| ID | Long PP | Long TG | RAM | VRAM | Long eligible | Short TG gain | Long TG gain |
|---|---:|---:|---:|---:|---|---:|---:|
| default | 24824.7 [23846.7, 25201.9] | 365.4 [361.1, 368.7] | 890.54 | 1032.62 | yes | +0.00% | +0.00% |
| 3 | 9114.7 [8567.5, 9255.8] | 370.7 [364.1, 380.7] | 882.86 | 760.62 | no | -1.58% | — |
| 7 | 6435.4 [5954.3, 7371.5] | 368.2 [366.8, 374.4] | 884.82 | 764.62 | no | -1.24% | — |
| 31 | 7108.7 [6795.8, 7626.4] | 365.1 [358.5, 378.3] | 886.73 | 764.62 | no | -0.95% | — |
| 55 | 7549.6 [7376.2, 7675.0] | 377.9 [353.9, 378.3] | 886.64 | 764.62 | no | -0.97% | — |
| 63 | 7843.9 [6830.2, 8050.9] | 375.9 [371.2, 376.6] | 882.95 | 760.62 | no | -0.09% | — |
| 71 | 16383.1 [12975.0, 17506.7] | 374.9 [357.2, 379.5] | 881.83 | 868.62 | yes | -0.77% | +2.60% |
| 75 | 9076.4 [8515.2, 9325.5] | 376.1 [370.6, 381.2] | 883.82 | 760.62 | no | -0.51% | — |
| 87 | 7577.7 [6536.2, 8270.0] | 377.3 [355.2, 380.2] | 883.74 | 760.62 | no | -1.83% | — |
| 95 | 15885.2 [14736.6, 16151.4] | 372.6 [354.7, 377.4] | 882.11 | 868.62 | yes | -2.18% | +1.95% |

## Estimated break-even for a resident model

Each row prices one independent search plus its three short confirmation runs.
Shared controls and this evaluation on the second workload are experimental overhead.
Savings use the difference in P/PP + G/TG between default and candidate.
Positive savings give the ceiling of cost divided by savings, in equivalent requests.
No payback means zero or negative savings. A dash means no eligible comparison.
A short confirmation failure blocks a payback claim on both workloads.

| Method | Seed | ID | Search s | Check s | Short saved ms | Short break-even | Long saved ms | Long break-even |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 11 | 7 | 41.03 | 5.48 | -10.528 | No payback | — | — |
| random | 29 | 87 | 42.94 | 5.69 | -11.091 | No payback | — | — |
| random | 47 | 71 | 43.90 | 5.57 | -1.459 | No payback | -12.393 | No payback |
| tpe | 11 | 3 | 40.14 | 5.48 | -11.458 | No payback | — | — |
| tpe | 29 | 95 | 40.35 | 5.34 | -4.241 | No payback | -16.514 | No payback |
| tpe | 47 | 31 | 40.63 | 5.70 | -10.465 | No payback | — | — |
| iwpso | 11 | 63 | 44.93 | 5.49 | -8.465 | No payback | — | — |
| iwpso | 29 | 75 | 40.25 | 5.54 | -9.584 | No payback | — | — |
| iwpso | 47 | 55 | 39.42 | 5.50 | -10.161 | No payback | — | — |

This approximation assumes repeated warm work with the same token counts.
It omits model reloads, tokenization, caching across requests, concurrency and
the effect of a populated context on decoding. No end-to-end request was timed.
A small difference can change sign under measurement noise.
