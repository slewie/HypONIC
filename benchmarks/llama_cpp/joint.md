# Direct latency of frozen selections

Qwen2.5-0.5B-Instruct Q4_K_M · NVIDIA GeForce RTX 4060 Laptop GPU · llama.cpp b13368 · CUDA

Three new processes per setting. Each measures three combined prompt and decode repetitions per length.
PG is the median [min, max] of process medians in ms. The estimate uses the original separate PP and TG rates.
A dash indicates missing data or failed constraints. Payback prices the original search and its short checks.
These synthetic timings exclude serving and tokenization. A small positive saving alone does not establish a repeatable gain.

## 256 prompt and 64 generated tokens

| Method | Seed | ID | PP tokens/s | TG tokens/s | Estimate ms | PG ms | Saved ms | Break-even requests |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | — | -1 | 21780.00 | 380.66 | 179.88 | 191.94 [191.27, 198.31] | — | — |
| random | 11 | 7 | 12688.91 | 375.95 | 190.41 | 204.60 [202.63, 208.21] | -12.67 | No payback |
| random | 29 | 87 | 12990.64 | 373.68 | 190.97 | 198.46 [198.27, 203.49] | -6.52 | No payback |
| random | 47 | 71 | 21497.43 | 377.73 | 181.34 | 192.85 [190.04, 205.75] | -0.91 | No payback |
| tpe | 11 | 3 | 12484.15 | 374.63 | 191.34 | 203.05 [203.05, 212.31] | -11.12 | No payback |
| tpe | 29 | 95 | 20891.82 | 372.37 | 184.12 | 190.66 [190.40, 192.62] | +1.27 | 35924 |
| tpe | 47 | 31 | 12418.68 | 377.06 | 190.35 | 205.29 [202.17, 209.90] | -13.35 | No payback |
| iwpso | 11 | 63 | 12757.01 | 380.32 | 188.35 | 200.30 [197.62, 201.46] | -8.37 | No payback |
| iwpso | 29 | 75 | 12506.66 | 378.70 | 189.47 | 206.56 [203.71, 206.67] | -14.62 | No payback |
| iwpso | 47 | 55 | 12630.87 | 376.97 | 190.04 | 203.82 [203.48, 211.37] | -11.88 | No payback |

## 1024 prompt and 128 generated tokens

| Method | Seed | ID | PP tokens/s | TG tokens/s | Estimate ms | PG ms | Saved ms | Break-even requests |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | — | -1 | 24824.66 | 365.44 | 391.51 | 403.39 [400.43, 414.43] | — | — |
| random | 11 | 7 | 6435.36 | 368.16 | 506.80 | 490.02 [486.15, 492.04] | — | — |
| random | 29 | 87 | 7577.69 | 377.32 | 474.37 | 475.88 [474.46, 483.67] | — | — |
| random | 47 | 71 | 16383.13 | 374.92 | 403.91 | 413.83 [411.42, 431.49] | -10.45 | No payback |
| tpe | 11 | 3 | 9114.72 | 370.71 | 457.63 | 468.10 [462.02, 471.90] | — | — |
| tpe | 29 | 95 | 15885.20 | 372.56 | 408.03 | 415.30 [412.85, 415.83] | -11.91 | No payback |
| tpe | 47 | 31 | 7108.72 | 365.06 | 494.67 | 490.25 [487.90, 497.31] | — | — |
| iwpso | 11 | 63 | 7843.88 | 375.87 | 471.09 | 477.15 [474.86, 482.61] | — | — |
| iwpso | 29 | 75 | 9076.40 | 376.14 | 453.12 | 466.35 [462.04, 470.28] | — | — |
| iwpso | 47 | 55 | 7549.65 | 377.86 | 474.38 | 487.89 [486.79, 498.23] | — | — |
