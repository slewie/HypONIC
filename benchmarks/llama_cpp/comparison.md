# Optimizer comparison

Qwen2.5-0.5B-Instruct Q4_K_M · NVIDIA GeForce RTX 4060 Laptop GPU · llama.cpp b13368 · CUDA

Choose on pass one and score the same ID on pass two. A smaller gap to the observed second-pass minimum is better.
Mean and median gaps include eligible results only. Hit counts include all seeds in the denominator.
Each duplicate costs one call. Seeds share the same two measured tables, so the 50 runs describe search variation only.

| Task | Calls | Method | Mean distinct | Eligible | Within 5% | Mean gap % | Median gap % |
|---|---:|---|---:|---:|---:|---:|---:|
| short | 10 | random | 10.0 | 50/50 | 36/50 | 2.96 | 0.70 |
| short | 10 | tpe1 | 9.4 | 50/50 | 39/50 | 2.78 | 0.70 |
| short | 10 | tpe5 | 9.5 | 50/50 | 39/50 | 2.79 | 0.70 |
| short | 10 | ga | 8.3 | 50/50 | 32/50 | 3.85 | 0.70 |
| short | 10 | pso | 8.6 | 50/50 | 30/50 | 4.70 | 0.70 |
| short | 10 | iwpso | 8.6 | 50/50 | 31/50 | 4.66 | 0.70 |
| short | 20 | random | 20.0 | 50/50 | 35/50 | 2.93 | 0.70 |
| short | 20 | tpe1 | 16.4 | 50/50 | 44/50 | 1.60 | 0.70 |
| short | 20 | tpe5 | 17.5 | 50/50 | 44/50 | 1.59 | 0.70 |
| short | 20 | ga | 13.1 | 50/50 | 34/50 | 3.32 | 0.70 |
| short | 20 | pso | 10.9 | 50/50 | 35/50 | 3.51 | 0.70 |
| short | 20 | iwpso | 11.1 | 50/50 | 34/50 | 4.09 | 0.70 |
| long | 10 | random | 10.0 | 50/50 | 27/50 | 12.27 | 4.46 |
| long | 10 | tpe1 | 9.6 | 50/50 | 36/50 | 8.32 | 3.24 |
| long | 10 | tpe5 | 9.7 | 50/50 | 38/50 | 7.38 | 2.66 |
| long | 10 | ga | 8.9 | 50/50 | 35/50 | 11.31 | 3.24 |
| long | 10 | pso | 9.2 | 50/50 | 33/50 | 12.43 | 3.24 |
| long | 10 | iwpso | 9.3 | 50/50 | 35/50 | 12.03 | 3.24 |
| long | 20 | random | 20.0 | 50/50 | 46/50 | 3.47 | 1.11 |
| long | 20 | tpe1 | 17.6 | 50/50 | 50/50 | 1.83 | 0.98 |
| long | 20 | tpe5 | 18.3 | 50/50 | 50/50 | 1.27 | 0.98 |
| long | 20 | ga | 15.3 | 50/50 | 46/50 | 3.95 | 3.24 |
| long | 20 | pso | 12.7 | 50/50 | 41/50 | 7.34 | 3.24 |
| long | 20 | iwpso | 13.4 | 50/50 | 39/50 | 9.36 | 3.24 |
| long | 50 | random | 50.0 | 50/50 | 50/50 | 1.12 | 0.98 |
| long | 50 | tpe1 | 34.3 | 50/50 | 50/50 | 0.98 | 0.98 |
| long | 50 | tpe5 | 35.9 | 50/50 | 50/50 | 0.98 | 0.98 |
| long | 50 | ga | 27.8 | 50/50 | 49/50 | 2.13 | 0.98 |
| long | 50 | pso | 17.7 | 50/50 | 46/50 | 4.41 | 1.24 |
| long | 50 | iwpso | 17.8 | 50/50 | 44/50 | 6.06 | 0.98 |
| limited | 10 | random | 10.0 | 50/50 | 17/50 | 23.07 | 14.99 |
| limited | 10 | tpe1 | 9.6 | 50/50 | 16/50 | 22.85 | 23.56 |
| limited | 10 | tpe5 | 9.7 | 50/50 | 18/50 | 21.38 | 14.99 |
| limited | 10 | ga | 9.0 | 50/50 | 10/50 | 32.28 | 30.69 |
| limited | 10 | pso | 9.3 | 50/50 | 10/50 | 33.56 | 30.69 |
| limited | 10 | iwpso | 9.3 | 50/50 | 8/50 | 34.52 | 30.33 |
| limited | 20 | random | 20.0 | 50/50 | 28/50 | 6.52 | 2.84 |
| limited | 20 | tpe1 | 18.1 | 50/50 | 31/50 | 5.16 | 2.84 |
| limited | 20 | tpe5 | 18.8 | 50/50 | 30/50 | 5.32 | 0.12 |
| limited | 20 | ga | 15.7 | 50/50 | 17/50 | 17.20 | 6.42 |
| limited | 20 | pso | 12.7 | 50/50 | 15/50 | 23.94 | 23.56 |
| limited | 20 | iwpso | 13.2 | 50/50 | 17/50 | 23.43 | 6.42 |
| limited | 50 | random | 50.0 | 50/50 | 38/50 | 1.54 | 0.00 |
| limited | 50 | tpe1 | 35.2 | 50/50 | 47/50 | 0.39 | 0.00 |
| limited | 50 | tpe5 | 37.6 | 50/50 | 47/50 | 0.39 | 0.00 |
| limited | 50 | ga | 29.5 | 50/50 | 27/50 | 5.80 | 2.84 |
| limited | 50 | pso | 21.1 | 50/50 | 21/50 | 10.46 | 6.42 |
| limited | 50 | iwpso | 19.8 | 50/50 | 27/50 | 9.96 | 2.84 |

## Fresh measurements at 20 calls, seed 0

Three new shuffled rounds for each unique pick and default. Times are median PG milliseconds.
A dash indicates no eligible pick or a failed memory cap. Shared IDs use the same observations.

| Task | Method | ID | Fresh ms | Fresh default ms |
|---|---|---:|---:|---:|
| short | random | 31 | 191.75 | 190.45 |
| short | tpe1 | 31 | 191.75 | 190.45 |
| short | tpe5 | 31 | 191.75 | 190.45 |
| short | ga | 31 | 191.75 | 190.45 |
| short | pso | 59 | 189.98 | 190.45 |
| short | iwpso | 59 | 189.98 | 190.45 |
| long | random | 29 | 135.79 | 140.74 |
| long | tpe1 | 29 | 135.79 | 140.74 |
| long | tpe5 | 29 | 135.79 | 140.74 |
| long | ga | 62 | 139.08 | 140.74 |
| long | pso | 63 | 141.56 | 140.74 |
| long | iwpso | 63 | 141.56 | 140.74 |
| limited | random | 59 | 165.32 | — |
| limited | tpe1 | 27 | 166.58 | — |
| limited | tpe5 | 59 | 165.32 | — |
| limited | ga | 27 | 166.58 | — |
| limited | pso | 12 | 200.11 | — |
| limited | iwpso | 12 | 200.11 | — |
