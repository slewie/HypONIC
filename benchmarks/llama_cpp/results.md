# Short workload results

Qwen2.5-0.5B-Instruct Q4_K_M · RTX 4060 Laptop GPU · llama.cpp b13368 · CUDA 12.4

[Protocol and reproduction](README.md) · [Per-process observations](short.csv)

PP256 and TG64, separate tests. The common search horizon is 39.422 s.
Default controls (13) have TG 376.83 [361.17, 382.00] tokens/s.
Controls passed the prespecified stability check.

## Search trajectories

Times in seconds include failed attempts. First hit uses the observed trial, before confirmation.
Ineligible counts completed measurements outside the limits. Errors count process, parser or telemetry failures.
The retrospective target is 362.20 tokens/s, 95% of the fastest eligible grid median.
A dash indicates no qualifying observation. Only the maximum budget contributes to these counts.

| Method | Seed | Calls | Distinct | Ineligible | Errors | Error cost (s) | First feasible (s) | First hit (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 11 | 20 | 20 | 6 | 0/20 | 0.00 | 7.15 | 15.02 | 41.03 |
| random | 29 | 20 | 20 | 5 | 0/20 | 0.00 | 5.58 | 9.79 | 42.94 |
| random | 47 | 20 | 20 | 9 | 0/20 | 0.00 | 5.01 | 13.71 | 43.90 |
| tpe | 11 | 20 | 20 | 3 | 0/20 | 0.00 | 4.18 | 16.97 | 40.14 |
| tpe | 29 | 20 | 19 | 3 | 0/20 | 0.00 | 4.20 | 4.20 | 40.35 |
| tpe | 47 | 20 | 19 | 4 | 0/20 | 0.00 | 2.06 | 22.79 | 40.63 |
| iwpso | 11 | 20 | 11 | 4 | 0/20 | 0.00 | 2.80 | 11.81 | 44.93 |
| iwpso | 29 | 20 | 16 | 3 | 0/20 | 0.00 | 2.26 | 15.26 | 40.25 |
| iwpso | 47 | 20 | 14 | 1 | 0/20 | 0.00 | 2.20 | 6.04 | 39.42 |

## Selection by budget

Each row takes the best feasible search TG so far. The last columns use fresh processes.
The same candidate ID shares a confirmation panel across methods and budgets.
A failed confirmation has no confirmed gain. The time row stops at the common horizon.

| Method | Seed | Budget | Calls | ID | Search TG | Confirmed PP | Confirmed TG | TG vs default |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 11 | 10 | 10 | 7 | 379.7 | 12688.9 | 375.9 | -1.24% |
| random | 11 | 20 | 20 | 7 | 379.7 | 12688.9 | 375.9 | -1.24% |
| random | 11 | time | 19 | 7 | 379.7 | 12688.9 | 375.9 | -1.24% |
| random | 29 | 10 | 10 | 87 | 380.9 | 12990.6 | 373.7 | -1.83% |
| random | 29 | 20 | 20 | 87 | 380.9 | 12990.6 | 373.7 | -1.83% |
| random | 29 | time | 18 | 87 | 380.9 | 12990.6 | 373.7 | -1.83% |
| random | 47 | 10 | 10 | 91 | 382.6 | 16401.0 | 376.1 | -1.20% |
| random | 47 | 20 | 20 | 71 | 382.9 | 21497.4 | 377.7 | -0.77% |
| random | 47 | time | 17 | 91 | 382.6 | 16401.0 | 376.1 | -1.20% |
| tpe | 11 | 10 | 10 | 35 | 367.9 | 17124.9 | 378.5 | -0.57% |
| tpe | 11 | 20 | 20 | 3 | 379.6 | 12484.2 | 374.6 | -1.58% |
| tpe | 11 | time | 19 | 3 | 379.6 | 12484.2 | 374.6 | -1.58% |
| tpe | 29 | 10 | 10 | 3 | 379.9 | 12484.2 | 374.6 | -1.58% |
| tpe | 29 | 20 | 20 | 95 | 382.8 | 20891.8 | 372.4 | -2.18% |
| tpe | 29 | time | 19 | 95 | 382.8 | 20891.8 | 372.4 | -2.18% |
| tpe | 47 | 10 | 10 | 15 | 361.9 | 12906.8 | 377.5 | -0.84% |
| tpe | 47 | 20 | 20 | 31 | 382.5 | 12418.7 | 377.1 | -0.95% |
| tpe | 47 | time | 19 | 31 | 382.5 | 12418.7 | 377.1 | -0.95% |
| iwpso | 11 | 10 | 10 | 63 | 376.5 | 12757.0 | 380.3 | -0.09% |
| iwpso | 11 | 20 | 20 | 63 | 376.5 | 12757.0 | 380.3 | -0.09% |
| iwpso | 11 | time | 17 | 63 | 376.5 | 12757.0 | 380.3 | -0.09% |
| iwpso | 29 | 10 | 10 | 71 | 376.4 | 21497.4 | 377.7 | -0.77% |
| iwpso | 29 | 20 | 20 | 75 | 382.2 | 12506.7 | 378.7 | -0.51% |
| iwpso | 29 | time | 19 | 75 | 382.2 | 12506.7 | 378.7 | -0.51% |
| iwpso | 47 | 10 | 10 | 55 | 382.8 | 12630.9 | 377.0 | -0.97% |
| iwpso | 47 | 20 | 20 | 55 | 382.8 | 12630.9 | 377.0 | -0.97% |
| iwpso | 47 | time | 20 | 55 | 382.8 | 12630.9 | 377.0 | -0.97% |

## Independent confirmation and reduced grid

Median [min, max] of three process medians in tokens/s. Memory is the maximum observed MiB.
All three runs must pass. G marks the eight exhaustively evaluated reference settings.
Knobs are threads / batch / microbatch / GPU layers / Flash Attention.

| ID | Knobs | PP | TG | RAM | VRAM | Eligible | TG vs default |
|---|---|---:|---:|---:|---:|---|---:|
| -1 | default | 21780.0 [21368.2, 21845.2] | 380.7 [377.5, 381.6] | 875.55 | 868.62 | yes | +0.00% |
| 3 | 2/64/64/25/on | 12484.2 [12367.1, 12555.9] | 374.6 [367.0, 380.2] | 874.31 | 752.62 | yes | -1.58% |
| 7 | 2/128/64/25/on | 12688.9 [12662.8, 12740.9] | 375.9 [373.9, 380.3] | 878.29 | 756.62 | yes | -1.24% |
| 10 G | 2/128/128/25/off | 15539.4 [15399.5, 15688.6] | 349.1 [336.9, 351.1] | 1122.55 | 812.62 | yes | -8.29% |
| 11 G | 2/128/128/25/on | 17091.6 [17043.4, 17116.2] | 381.3 [373.7, 383.1] | 874.30 | 792.62 | yes | +0.16% |
| 15 | 2/256/64/25/on | 12906.8 [12904.8, 13030.6] | 377.5 [373.3, 378.7] | 878.65 | 756.62 | yes | -0.84% |
| 22 G | 2/256/256/25/off | 19302.3 [19275.4, 19412.2] | 348.6 [348.3, 351.0] | 1122.08 | 888.62 | yes | -8.41% |
| 23 G | 2/256/256/25/on | 21607.6 [21433.7, 21845.8] | 377.2 [372.8, 381.4] | 875.05 | 868.62 | yes | -0.91% |
| 31 | 4/128/64/25/on | 12418.7 [12416.8, 12754.3] | 377.1 [376.5, 378.4] | 876.46 | 756.62 | yes | -0.95% |
| 35 | 4/128/128/25/on | 17124.9 [16984.6, 17147.5] | 378.5 [373.2, 382.0] | 874.39 | 792.62 | yes | -0.57% |
| 55 | 6/128/64/25/on | 12630.9 [12473.0, 12696.3] | 377.0 [375.2, 377.5] | 878.68 | 756.62 | yes | -0.97% |
| 63 | 6/256/64/25/on | 12757.0 [12636.3, 13115.2] | 380.3 [376.1, 382.9] | 878.57 | 756.62 | yes | -0.09% |
| 71 | 6/256/256/25/on | 21497.4 [20669.3, 21661.9] | 377.7 [370.9, 378.4] | 875.46 | 868.62 | yes | -0.77% |
| 75 | 8/64/64/25/on | 12506.7 [12377.1, 12508.7] | 378.7 [377.4, 379.9] | 874.94 | 752.62 | yes | -0.51% |
| 82 G | 8/128/128/25/off | 15572.3 [14359.0, 15689.9] | 350.1 [349.1, 350.2] | 1123.02 | 812.62 | yes | -8.02% |
| 83 G | 8/128/128/25/on | 16835.8 [16794.5, 16850.9] | 369.0 [364.3, 372.5] | 874.57 | 792.62 | yes | -3.07% |
| 87 | 8/256/64/25/on | 12990.6 [12327.9, 13095.8] | 373.7 [373.5, 381.7] | 878.63 | 756.62 | yes | -1.83% |
| 91 | 8/256/128/25/on | 16401.0 [16231.4, 16671.9] | 376.1 [364.2, 380.6] | 878.68 | 796.62 | yes | -1.20% |
| 94 G | 8/256/256/25/off | 19284.8 [19044.6, 19327.5] | 347.6 [342.9, 348.0] | 1122.00 | 888.62 | yes | -8.67% |
| 95 G | 8/256/256/25/on | 20891.8 [19479.7, 21757.2] | 372.4 [368.5, 379.5] | 875.50 | 868.62 | yes | -2.18% |

## Cost accounting

| Phase | Status | Attempts | Attempt seconds |
|---|---|---:|---:|
| confirm | ok | 60 | 114.68 |
| control | ok | 13 | 24.42 |
| search | ok | 142 | 289.54 |
| search | pp_floor | 38 | 83.59 |

Median seconds per parsed process including ineligible attempts, in phase order.

- setup_s 0.566
- warmup_s 0.121
- steady_s 0.592
- wall_s 1.934
