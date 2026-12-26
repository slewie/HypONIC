# Warm server throughput

Qwen2.5-0.5B-Instruct Q4_K_M · NVIDIA GeForce RTX 4060 Laptop GPU · llama.cpp b13368 · CUDA

2 clients, 24 requests per round and 3 fresh servers per setting. Two warm-up requests per server are excluded.
Require exact answers, p95 time to first content at most 80 ms in each round, process RAM up to 2048 MiB and device memory up to 1536 MiB.
Rates are completions per second. The table shows the largest round p95 and observed peaks across rounds.

| Grid ID | Eligible | Median req/s [min, max] | p95 TTFT ms | RAM / VRAM MiB | Exact | Prompt / generated tokens |
|---|---|---:|---:|---:|---:|---:|
| default | yes | 26.88 [24.94, 30.00] | 49.43 | 918.8 / 794.6 | 72/72 | 57–67 / 7 |
| 31 | yes | 27.33 [27.32, 31.57] | 48.83 | 924.2 / 794.6 | 72/72 | 57–67 / 7 |
| 29 | yes | 28.96 [28.49, 29.41] | 44.99 | 924.4 / 794.6 | 72/72 | 57–67 / 7 |
| 27 | yes | 28.14 [24.26, 29.99] | 54.96 | 920.0 / 776.6 | 72/72 | 57–67 / 7 |
| 11 | yes | 23.22 [22.61, 24.11] | 55.88 | 929.0 / 778.6 | 72/72 | 57–67 / 7 |

Highest eligible median in these rounds: ID 29.
The same short notes recur in every round. These ranges describe this run on one host. Three rounds cannot establish a stable speedup.

[Protocol](README.md#warm-server-workload) · [Texts](dispatch.jsonl) · [Measurements](serving.json)
