# Long workload at matched profile order

Qwen2.5-0.5B-Instruct Q4_K_M · NVIDIA GeForce RTX 4060 Laptop GPU · llama.cpp b13368 · CUDA

IDs 28 and 29 share 2 threads, batch 512, 25 GPU layers and Flash Attention on. Microbatch changes from 256 to 512. Default is a separate control.

Each block runs three separate processes in shuffled order. Within a block all processes use the same workload order. Times are PG2048+16 medians of three repetitions in ms. Positive savings favor ID 29. This post-hoc check covers one pair on one machine.

| Block | First profile | Default | ID 28 | ID 29 | Saved vs 28 | Saved vs default |
|---:|---|---:|---:|---:|---:|---:|
| 1 | short | 145.68 | 161.99 | 135.44 | +16.39% | +7.03% |
| 2 | long | 142.86 | 167.84 | 140.27 | +16.43% | +1.81% |
| 3 | long | 141.38 | 165.10 | 137.68 | +16.61% | +2.62% |
| 4 | short | 137.85 | 167.74 | 136.42 | +18.67% | +1.03% |

Total cost of the 12 processes including retries: 30.91 s.
