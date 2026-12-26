# Separate searches by workload

Qwen2.5-0.5B-Instruct Q4_K_M · NVIDIA GeForce RTX 4060 Laptop GPU · llama.cpp b13368 · CUDA

Threads, batch, microbatch, GPU layers, Flash Attention. Control uses 8 threads.
Short uses PG256+64. Long and limited use PG2048+16. Time is in ms.
Limited requires at most 900 MiB observed GPU use across both tests in each process.
Select the best eligible point on the first pass, then look it up unchanged on the second.
The second-pass minimum is a diagnostic. A dash means no eligible result.

| Workload | Eligible first / second | Grid size | First pick | First ms | Checked ms | Default checked ms | Second minimum ms |
|---|---:|---:|---|---:|---:|---:|---:|
| short | 32 / 32 | 32 | 31 (2/2048/512/25/on) | 189.27 | 190.91 | 190.95 | 189.58 |
| long | 64 / 64 | 64 | 29 (2/512/512/25/on) | 136.32 | 136.10 | 141.44 | 134.79 |
| limited | 32 / 32 | 64 | 27 (2/256/256/25/on) | 165.80 | 164.10 | — | 164.10 |

## Short-workload pairs

PG256+64 caps both sizes at 320 tokens in these measurements. The original search keeps four sizes with equal effective batch and microbatch. The expanded search keeps the last ID for each of the six effective pairs, including the default-sized pair.

| ID modulo 8 | Requested | Effective | Original | Expanded |
|---:|---:|---:|---:|---:|
| 0 | 64/64 | 64/64 | yes | yes |
| 1 | 128/128 | 128/128 | yes | yes |
| 2 | 256/64 | 256/64 | no | yes |
| 3 | 256/256 | 256/256 | yes | yes |
| 4 | 512/256 | 320/256 | no | yes |
| 5 | 512/512 | 320/320 | no | no |
| 6 | 1024/512 | 320/320 | no | no |
| 7 | 2048/512 | 320/320 | yes | yes |

## Matched long-workload settings

Median reduction in time across eight pairs with equal threads, offload and attention. Positive values are faster.

Even IDs run short first on pass one and long first on pass two. Odd IDs do the opposite. Changing parity also changes order within a pass. Single-pass differences for these pairs cannot isolate the effect of a batch setting. The last column averages each ID's two times before computing the paired reductions. This descriptive average reuses both passes.

| Batch / microbatch change | First pass | Second pass | Both orders |
|---|---:|---:|---:|
| 256/256 to 512/256 | +0.53% (4/8 faster) | +2.09% (5/8 faster) | -0.29% (4/8 faster) |
| 512/256 to 512/512 | +11.34% (8/8 faster) | +15.34% (8/8 faster) | +14.60% (8/8 faster) |
| 512/512 to 2048/512 | -4.24% (2/8 faster) | -0.06% (4/8 faster) | -1.28% (2/8 faster) |
