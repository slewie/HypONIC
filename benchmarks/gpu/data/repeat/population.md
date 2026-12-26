# Running IWPSO in batches

First use includes specialization. Later shapes in the same process
can reuse code. Full time is the uninstrumented median [min, max]
over seeds 0–4. A separate replay synchronizes the incumbent after
each batch, including initialization. Hit times cover successes only.
They can exceed full times because of synchronization. Peaks are maxima
from tracemalloc (CPU) or allocated tensor bytes (CUDA), excluding
the runtime, cached memory and the fixed host dataset.

| Objective | P × D | Backend | First ms | Full ms | End score | Hits | Hit ms | Peak MiB |
|---|---|---|---:|---|---:|---:|---|---:|
| sphere | 32 × 16 | numpy | 8.75 | 1.58 [1.53, 1.75] | 0.03283 | 5/5 | 0.68 [0.13, 0.89] | 0.03 |
| sphere | 32 × 16 | eager | 440.10 | 21.06 [19.75, 24.17] | 0.02009 | 5/5 | 10.52 [5.78, 14.96] | 0.03 |
| sphere | 32 × 16 | compiled | 8775.50 | 10.20 [9.84, 10.54] | 0.02009 | 5/5 | 5.13 [3.17, 7.82] | 0.02 |
| sphere | 256 × 64 | numpy | 3.75 | 3.67 [3.57, 5.30] | 0.04218 | 5/5 | 2.19 [1.53, 2.97] | 0.76 |
| sphere | 256 × 64 | eager | 20.10 | 20.54 [20.47, 29.25] | 0.06342 | 5/5 | 11.73 [9.70, 19.52] | 0.76 |
| sphere | 256 × 64 | compiled | 11.73 | 10.46 [10.02, 10.51] | 0.06342 | 5/5 | 5.91 [5.26, 9.39] | 0.38 |
| sphere | 1024 × 128 | numpy | 22.02 | 22.56 [19.76, 23.16] | 0.09077 | 3/5 | 17.22 [14.84, 18.27] | 6.02 |
| sphere | 1024 × 128 | eager | 24.61 | 22.22 [20.25, 22.65] | 0.08074 | 4/5 | 13.62 [12.44, 20.71] | 6.02 |
| sphere | 1024 × 128 | compiled | 12.38 | 10.41 [10.32, 11.02] | 0.08074 | 4/5 | 7.00 [6.18, 11.35] | 3.03 |
| sphere | 4096 × 256 | numpy | 419.10 | 399.46 [393.79, 424.09] | 0.07038 | 5/5 | 291.00 [180.42, 407.28] | 48.07 |
| sphere | 4096 × 256 | eager | 27.05 | 32.23 [20.35, 138.34] | 0.10390 | 2/5 | 62.25 [21.66, 102.84] | 48.07 |
| sphere | 4096 × 256 | compiled | 18.47 | 10.40 [10.20, 11.36] | 0.10390 | 2/5 | 9.60 [8.40, 10.79] | 24.10 |
| ensemble | 256 × 64 | numpy | 19.80 | 20.15 [18.90, 25.46] | 0.03242 | 5/5 | 4.52 [1.81, 9.02] | 2.57 |
| ensemble | 256 × 64 | eager | 85.14 | 29.41 [27.42, 37.40] | 0.03416 | 5/5 | 4.87 [3.79, 7.49] | 9.89 |
| ensemble | 256 × 64 | compiled | 783.78 | 17.59 [15.34, 18.90] | 0.03416 | 5/5 | 3.70 [2.96, 5.35] | 9.88 |

## Instrumented replay

Median milliseconds per stage across five separate replays. The final
column is the median of within-run shares of the instrumented total.
CUDA events include launch gaps. Input preparation includes any host
to device copy. Sync covers the initial validity check. Result includes
returning the winning vector and scalars. Instrumentation particularly
affects small populations. Stage times do not sum to uninstrumented wall time.

| Workload | Backend | Inputs | RNG | Motion | Objective | Records | Sync | Result | Largest share |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| sphere 32 × 16 | numpy | 0.001 | 0.158 | 0.387 | 0.209 | 0.528 | 0.003 | 0.004 | records 41% |
| sphere 32 × 16 | eager | 0.007 | 1.443 | 8.271 | 1.907 | 12.909 | 0.190 | 0.262 | records 52% |
| sphere 32 × 16 | compiled | 0.008 | 1.515 | 3.352 | 3.283 | 4.122 | 0.209 | 0.211 | records 33% |
| sphere 256 × 64 | numpy | 0.000 | 0.320 | 1.548 | 0.532 | 0.995 | 0.003 | 0.004 | motion 45% |
| sphere 256 × 64 | eager | 0.008 | 1.538 | 8.182 | 2.027 | 13.604 | 0.184 | 0.284 | records 51% |
| sphere 256 × 64 | compiled | 0.009 | 1.613 | 3.414 | 3.342 | 4.323 | 0.211 | 0.225 | records 32% |
| sphere 1024 × 128 | numpy | 0.000 | 1.355 | 11.069 | 2.752 | 4.059 | 0.004 | 0.007 | motion 58% |
| sphere 1024 × 128 | eager | 0.007 | 1.504 | 7.299 | 1.958 | 12.224 | 0.177 | 0.199 | records 52% |
| sphere 1024 × 128 | compiled | 0.006 | 1.477 | 3.470 | 3.332 | 4.250 | 0.221 | 0.230 | records 32% |
| sphere 4096 × 256 | numpy | 0.001 | 10.946 | 282.508 | 65.307 | 35.603 | 0.013 | 0.013 | motion 71% |
| sphere 4096 × 256 | eager | 0.009 | 1.569 | 19.839 | 4.514 | 9.433 | 0.119 | 0.336 | motion 60% |
| sphere 4096 × 256 | compiled | 0.007 | 1.936 | 4.358 | 2.067 | 4.277 | 0.188 | 0.231 | motion 33% |
| ensemble 256 × 64 | numpy | 0.002 | 0.561 | 2.091 | 16.242 | 1.883 | 0.004 | 0.009 | objective 78% |
| ensemble 256 × 64 | eager | 0.759 | 1.538 | 7.670 | 15.809 | 8.589 | 0.189 | 0.251 | objective 42% |
| ensemble 256 × 64 | compiled | 0.726 | 1.621 | 4.242 | 11.650 | 1.300 | 0.247 | 0.239 | objective 57% |
