# Transfer to two new GGUF models

PG1536+24 (long) and PG128+96 (decode) share a process, with long first. Each time is a median of three repetitions. Brackets give process ranges. ID −1 is the unmodified default. See the [fixed protocol](protocol.json) and [commands](README.md).

## Smol

SmolLM2-360M-Instruct-Q4_K_M.gguf · NVIDIA GeForce RTX 4060 Laptop GPU · b13368 · CUDA

Device cap 737 MiB from calibration peaks 708.62 and 766.62 MiB. Default uses 8 threads. Effective default ID 23.

| Pass | Under cap / 24 | Default long ms | Default decode ms | Best long ID (ms) | Best decode ID (ms) | Best capped long ID (ms) | Process s |
|---|---:|---|---|---|---|---|---:|
| 1 | 16 | 134.36 [133.14, 136.58] | 234.95 [232.36, 236.66] | 11 (130.23) | 23 (232.94) | 9 (210.51) | 87.17 |
| 2 | 16 | 135.29 [133.18, 138.07] | 234.27 [230.03, 239.92] | 11 (129.98) | 22 (230.93) | 9 (196.76) | 81.43 |

### Live searches

One independent 20-call capped search per method with the same initial proposals. Wall time includes optimizer overhead. Confirmation cost prices all three fresh processes for the final pick. Shared picks use identical observations.

| Method | ID at 10 | ID at 20 | Search wall s | Attempt s | Check s |
|---|---:|---:|---:|---:|---:|
| random | 21 | 9 | 65.22 | 65.03 | 8.08 |
| tpe1 | 21 | 9 | 65.96 | 65.70 | 8.08 |
| local | 21 | 21 | 63.70 | 63.53 | 8.05 |
| tpe | 3 | 3 | 66.90 | 66.64 | 8.56 |

### Fresh controls and finalists

Union of seed-1000 live and table choices at 10 and 20 calls for the capped task, plus default. Medians and ranges include all observations. The cap column counts feasible blocks.

| ID | Long ms | Decode ms | Peak MiB | Under cap / 3 | Checks s |
|---|---|---|---:|---:|---:|
| -1 | 135.17 [132.93, 140.74] | 231.52 [230.90, 238.98] | 766.62 | 0 | 7.35 |
| 3 | 246.61 [231.97, 247.63] | 267.66 [266.27, 278.73] | 680.62 | 3 | 8.56 |
| 9 | 214.63 [194.79, 238.31] | 238.21 [229.76, 252.59] | 690.62 | 3 | 8.08 |
| 21 | 234.69 [195.67, 235.92] | 253.89 [229.17, 257.88] | 690.62 | 3 | 8.05 |

### Warm servers

Default and final live IDs with two concurrent clients. Report median and range of completions/s, worst round p95 time to first content, peak memory, token ranges and exact answers. The benchmark cap applies only to the joint workloads. Incorrect replies still count as completions.

These rounds reuse the same 12 notes. Only the recorded correctness flags are available. The response text cannot be rechecked.

| ID | Completions/s | p95 ms | RAM / VRAM MiB | Prompt / generated | Exact |
|---|---|---:|---:|---:|---:|
| -1 | 20.29 [19.71, 28.08] | 61.84 | 745.05 / 780.62 | 57–59 / 7–12 | 3/36 |
| 3 | 25.03 [20.46, 27.55] | 56.21 | 751.86 / 758.62 | 57–59 / 7–12 | 7/36 |
| 9 | 24.74 [23.54, 25.93] | 60.30 | 738.86 / 762.62 | 57–59 / 7–12 | 1/36 |
| 21 | 19.86 [19.28, 24.01] | 60.38 | 738.55 / 762.62 | 57–59 / 7–12 | 3/36 |

### Physical measurement cost

Each process counts once, including shared finalists. The total excludes compatibility checks, offline path generation and time outside the measured attempts. Server seconds include startup and shutdown.

| Phase | Processes | Seconds |
|---|---:|---:|
| Calibration | 2 | 6.89 |
| Paired panels | 56 | 168.59 |
| Live searches | 80 | 260.90 |
| Fresh checks | 12 | 32.04 |
| Warm servers | 12 | 24.77 |
| Total | 162 | 493.19 |

## Qwen

qwen2.5-1.5b-instruct-q4_k_m.gguf · NVIDIA GeForce RTX 4060 Laptop GPU · b13368 · CUDA

Device cap 1513 MiB from calibration peaks 1396.62 and 1630.62 MiB. Default uses 8 threads. Effective default ID 23.

| Pass | Under cap / 24 | Default long ms | Default decode ms | Best long ID (ms) | Best decode ID (ms) | Best capped long ID (ms) | Process s |
|---|---:|---|---|---|---|---|---:|
| 1 | 16 | 274.81 [272.44, 278.17] | 524.61 [518.86, 530.03] | 11 (275.18) | 11 (522.03) | 21 (346.45) | 153.53 |
| 2 | 16 | 273.76 [271.77, 275.70] | 520.54 [518.90, 525.01] | 23 (275.33) | 23 (519.78) | 9 (343.41) | 158.76 |

### Live searches

One independent 20-call capped search per method with the same initial proposals. Wall time includes optimizer overhead. Confirmation cost prices all three fresh processes for the final pick. Shared picks use identical observations.

| Method | ID at 10 | ID at 20 | Search wall s | Attempt s | Check s |
|---|---:|---:|---:|---:|---:|
| random | 21 | 9 | 112.41 | 112.21 | 14.97 |
| tpe1 | 21 | 9 | 116.35 | 116.09 | 14.97 |
| local | 21 | 21 | 111.31 | 111.12 | 16.19 |
| tpe | 21 | 21 | 107.40 | 107.16 | 16.19 |

### Fresh controls and finalists

Union of seed-1000 live and table choices at 10 and 20 calls for the capped task, plus default. Medians and ranges include all observations. The cap column counts feasible blocks.

| ID | Long ms | Decode ms | Peak MiB | Under cap / 3 | Checks s |
|---|---|---|---:|---:|---:|
| -1 | 276.11 [272.42, 277.64] | 523.93 [518.86, 529.30] | 1630.62 | 0 | 14.84 |
| 9 | 349.14 [345.73, 349.17] | 539.09 [530.69, 546.83] | 1400.62 | 3 | 14.97 |
| 21 | 346.36 [343.19, 367.28] | 527.09 [526.03, 544.81] | 1400.62 | 3 | 16.19 |

### Warm servers

Default and final live IDs with two concurrent clients. Report median and range of completions/s, worst round p95 time to first content, peak memory, token ranges and exact answers. The benchmark cap applies only to the joint workloads. Incorrect replies still count as completions.

These rounds reuse the same 12 notes. Only the recorded correctness flags are available. The response text cannot be rechecked.

| ID | Completions/s | p95 ms | RAM / VRAM MiB | Prompt / generated | Exact |
|---|---|---:|---:|---:|---:|
| -1 | 19.06 [17.69, 19.54] | 65.12 | 1457.79 / 1452.62 | 55–57 / 7–7 | 36/36 |
| 9 | 19.72 [19.07, 22.01] | 59.52 | 1445.54 / 1402.62 | 55–57 / 7–7 | 36/36 |
| 21 | 22.08 [19.17, 22.19] | 60.16 | 1445.47 / 1402.62 | 55–57 / 7–7 | 36/36 |

### Physical measurement cost

Each process counts once, including shared finalists. The total excludes compatibility checks, offline path generation and time outside the measured attempts. Server seconds include startup and shutdown.

| Phase | Processes | Seconds |
|---|---:|---:|
| Calibration | 2 | 11.32 |
| Paired panels | 56 | 312.30 |
| Live searches | 80 | 446.58 |
| Fresh checks | 9 | 46.01 |
| Warm servers | 9 | 26.56 |
| Total | 156 | 842.76 |

## Combined process time

Across both models, 318 measured processes took 1,335.94 seconds. This sum uses unrounded durations and counts shared checks once.
