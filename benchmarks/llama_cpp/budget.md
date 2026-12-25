# Budget and repeat measurements

Qwen2.5-0.5B-Instruct Q4_K_M · NVIDIA GeForce RTX 4060 Laptop GPU · llama.cpp b13368 · CUDA

All methods start with the default-equivalent point. Compare with the [original trajectories](comparison.md).
The table is fixed. Each method gets 20 distinct IDs including uniformly sampled replacements for duplicates.
Gaps are means among eligible picks against the observed second-pass minimum.

| Task | Method | Original duplicate share | Eligible / 50 | Mean gap % |
|---|---|---:|---:|---:|
| short | random | 0.0% | 50 | 2.35 |
| short | tpe1 | 17.8% | 50 | 1.30 |
| short | tpe5 | 12.5% | 50 | 1.91 |
| short | ga | 34.6% | 50 | 2.03 |
| short | pso | 45.7% | 50 | 2.13 |
| short | iwpso | 44.5% | 50 | 2.15 |
| long | random | 0.0% | 50 | 2.17 |
| long | tpe1 | 12.0% | 50 | 1.59 |
| long | tpe5 | 8.5% | 50 | 1.40 |
| long | ga | 23.6% | 50 | 1.99 |
| long | pso | 36.5% | 50 | 2.27 |
| long | iwpso | 32.8% | 50 | 2.32 |
| limited | random | 0.0% | 50 | 6.60 |
| limited | tpe1 | 9.3% | 50 | 6.16 |
| limited | tpe5 | 6.0% | 50 | 5.86 |
| limited | ga | 21.5% | 50 | 11.59 |
| limited | pso | 36.3% | 50 | 9.34 |
| limited | iwpso | 33.9% | 50 | 11.98 |

## Selection by repeated measurements

Pool the six seed-0 candidate lists per workload. Remeasure the two best eligible alternatives and default in three new rounds.
Select by the median across fresh processes. Show the untouched second-pass score separately. A dash indicates missing or ineligible.

| Task | Alternatives | Selected | Fresh median ms | Second-pass ms | Fresh cost s |
|---|---|---|---:|---:|---:|
| short | [31, 59] | 31 | 191.85 | 190.91 | 22.63 |
| long | [29, 30] | 30 | 136.99 | 134.79 | 21.75 |
| limited | [27, 59] | 27 | 166.30 | 164.10 | 22.58 |

## Eight settings per process

Each row covers the same eight configurations and both tests. Wall time excludes the coordinator.
Peak memory is shared across the grouped process. Eligibility decisions still use isolated processes.
Timing differences include order, model reuse and run-to-run noise.

| Pass | Isolated s | Grouped s | Ratio | Median absolute time change | Max change | Group RAM / VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 22.94 | 14.66 | 1.56x | 1.83% | 11.03% | 1171 / 929 |
| 2 | 23.04 | 15.21 | 1.51x | 1.99% | 8.78% | 1173 / 929 |
